"""Predeclared zero-update and fixed-epoch shuffled-label controls."""

from hashlib import sha256
from time import perf_counter
from uuid import uuid4

import mlflow
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats.contingency import association as categorical_association

from src.data.cached_features import CachedFeatureDataset
from src.data.multimodal import frozen_samples
from src.features.extract import file_hash
from src.models.multimodal import build_model
from src.tracking.local import resources
from src.training.baselines import metadata_matrix
from src.training.checkpoint import atomic_write, write_json
from src.training.config import SEEDS, SHUFFLE_SEEDS, authorize, load_config
from src.training.engine import train_one_epoch
from src.training.predictions import prediction_payload, write_private
from src.training.provenance import environment, fingerprint, git, source_fingerprints
from src.training.reporting import render_reports
from src.training.reproducibility import device_for, loader, seed_execution
from src.training.runner import OUTPUT, _criterion, _timed_validation
from src.training.shuffled_labels import ShuffledTrainingLabels
from src.training.similarity import prediction_groups
from src.training.tracking import track_attempt

ZERO_UPDATE = "zero_update"
FIXED_SHUFFLE = "fixed_epoch_shuffled_labels"
FIXED_EPOCHS = (1, 3, 15)


def weight_fingerprint(state):
    """Hash names, dtype, shape and little-endian bytes, independent of device."""
    tensors = {}
    for name, value in state.items():
        array = value.detach().cpu().contiguous().numpy()
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        tensors[name] = (
            array.dtype.str,
            list(array.shape),
            sha256(array.tobytes()).hexdigest(),
        )
    return fingerprint(tensors)


def score_distribution(predictions):
    def describe(values):
        low, median, high = np.quantile(values, [0.05, 0.5, 0.95])
        return {
            "min": float(np.min(values)),
            "p05": float(low),
            "median": float(median),
            "p95": float(high),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "population_sd": float(np.std(values)),
        }

    return {name: describe(predictions[name]) for name in ("probabilities", "logits")}


def permutation_audit(dataset, shuffled, samples):
    if dataset.examples != tuple(
        (row["id"], row["label"], row["language"]) for row in samples
    ):
        raise ValueError("training metadata disagrees with the frozen cache order")
    original = np.array([row["label"] for row in samples])
    permuted = np.array(shuffled.labels)
    languages = np.array([row["language"] for row in samples])
    features = metadata_matrix(samples, ("word_count", "duration"))

    def association(values):
        by_language = {
            language: support(values[languages == language])
            for language in sorted(set(languages))
        }
        table = [list(counts.values()) for counts in by_language.values()]
        return {
            "r_original_label": float(np.corrcoef(values, original)[0, 1]),
            "r_word_count": float(np.corrcoef(values, features[:, 0])[0, 1])
            if np.ptp(features[:, 0])
            else None,
            "r_duration": float(np.corrcoef(values, features[:, 1])[0, 1])
            if np.ptp(features[:, 1])
            else None,
            "language_support": by_language,
            "language_cramers_v": float(categorical_association(table))
            if len(table) > 1
            else None,
        }

    def support(values):
        return {
            "legitimate": int(np.count_nonzero(values == 0)),
            "fraudulent": int(np.count_nonzero(values == 1)),
        }

    return {
        **shuffled.provenance,
        "original_support": support(original),
        "shuffled_support": support(permuted),
        "unchanged_labels": int(np.count_nonzero(original == permuted)),
        "original_label_agreement": float(np.mean(original == permuted)),
        "original_associations": association(original),
        "shuffled_associations": association(permuted),
    }


def _fixed_training(
    root, directory, model, device, config, criterion, split, shuffle_seed
):
    training = config["training"]
    dataset = CachedFeatureDataset("train", root=root)
    shuffled = ShuffledTrainingLabels(dataset, shuffle_seed)
    samples = frozen_samples(root, split, partitions=("train",))["train"]
    audit = permutation_audit(dataset, shuffled, samples)
    expected = {
        example[0]: label
        for example, label in zip(dataset.examples, shuffled.labels, strict=True)
    }
    batches = loader(shuffled, training, shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    history, checkpoints = [], {}
    steps = 0
    checkpoint_dir = directory / "checkpoints"
    checkpoint_dir.mkdir()
    for epoch in range(1, FIXED_EPOCHS[-1] + 1):
        result = train_one_epoch(
            model,
            batches,
            criterion,
            optimizer,
            device,
            clip=training["gradient_clip_norm"],
            threshold=0.5,
            expected_targets=expected,
        )
        if result["optimizer_steps"] != len(batches):
            raise RuntimeError(
                "fixed control did not update every verified training batch"
            )
        steps += result["optimizer_steps"]
        history.append({"epoch": epoch, "global_optimizer_steps": steps, **result})
        mlflow.log_metrics(
            {
                **{
                    f"train_shuffled.{key}": value
                    for key, value in result["metrics"].items()
                    if value is not None
                },
                "optimizer_steps": steps,
                "verified_batches": result["target_verification"]["verified_batches"],
            },
            step=epoch,
        )
        if epoch in FIXED_EPOCHS:
            path = checkpoint_dir / f"epoch-{epoch}.safetensors"
            state = {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            }
            atomic_write(path, lambda target, state=state: save_file(state, target))
            checkpoints[epoch] = path
    return history, checkpoints, audit, dataset.cache_fingerprints


def run_control(root, protocol, *, seed, shuffle_seed, execute_flag, split, data, uri):
    if protocol not in (ZERO_UPDATE, FIXED_SHUFFLE):
        raise ValueError("unknown negative-control protocol")
    authorize(protocol, execute_flag)
    if protocol == ZERO_UPDATE and (seed not in SEEDS or shuffle_seed is not None):
        raise ValueError(
            "zero-update control requires a predefined initialization seed"
        )
    fixed = protocol == FIXED_SHUFFLE
    if fixed and (seed != 42 or shuffle_seed not in SHUFFLE_SEEDS):
        raise ValueError("fixed control requires seed 42 and a predefined shuffle seed")

    config = load_config(
        root / "params.yaml", architecture="concat", seed=seed, protocol="pilot"
    )
    training = config["training"]
    if fixed and any(
        training[key] != value
        for key, value in {
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 32,
            "precision": "float32",
            "scheduler": "disabled",
            "positive_weight": None,
            "gradient_clip_norm": 1.0,
        }.items()
    ):
        raise ValueError(
            "fixed control requires the approved optimizer and training settings"
        )
    config["experiment"] = {"protocol": protocol}
    config["evaluation"]["save_private_predictions"] = True
    config["training"].pop("patience")
    config["training"].pop("monitor")
    config["training"].pop("improvement_tolerance")
    config["training"]["max_epochs"] = FIXED_EPOCHS[-1] if fixed else 0

    endpoints = FIXED_EPOCHS if fixed else (0,)
    policy = {
        "primary_epoch": endpoints[-1],
        "evaluated_epochs": list(endpoints),
        "early_stopping": False,
        "validation_selection": False,
        "validation_during_training": False,
    }
    run_id = f"{protocol}-{uuid4().hex}"
    directory = root / OUTPUT / "diagnostics" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    report_dir = directory / "reports"
    report_dir.mkdir()
    phase = ["initialization"]
    begin = perf_counter()

    with track_attempt(uri, "VishGuard/Diagnostics", run_id, phase=phase) as mlflow_id:
        device = device_for(training)
        source = source_fingerprints(root)
        system = environment(device)
        seed_execution(training, device)
        model = build_model(config["model"]).to(device)
        initial = weight_fingerprint(model.state_dict())
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        criterion = _criterion(training, device)
        mlflow.log_params(
            {
                "diagnostic_type": protocol,
                "protocol": protocol,
                "initialization_seed": seed,
                "architecture": model.variant,
                "threshold": config["evaluation"]["threshold"],
                "shuffle_seed": shuffle_seed,
                "initial_weights_sha256": initial,
                "primary_epoch": endpoints[-1],
                "evaluated_epochs": str(list(endpoints)),
                "validation_selection": False,
                "early_stopping": False,
                "private_predictions": True,
                "dataset_sha256": data["dataset_sha256"],
                "split_version": data["split_version"],
                "train_manifest_sha256": data["split_files"]["train_ids.csv"],
                "validation_manifest_sha256": data["split_files"]["val_ids.csv"],
                "source_sha256": fingerprint(source),
                "environment_sha256": fingerprint(system),
                **{f"training.{key}": value for key, value in training.items()},
            }
        )
        history, checkpoints, permutation, caches = [], {}, None, {}
        if fixed:
            phase[0] = "training"
            history, checkpoints, permutation, caches["train"] = _fixed_training(
                root, directory, model, device, config, criterion, split, shuffle_seed
            )
            mlflow.log_params(
                {
                    "permutation_sha256": permutation["permutation_sha256"],
                    "original_label_agreement": permutation["original_label_agreement"],
                }
            )
        phase[0] = "validation"
        model.eval()
        steps = history[-1]["global_optimizer_steps"] if history else 0
        validation = CachedFeatureDataset("val", root=root)
        caches["val"] = validation.cache_fingerprints
        batches = loader(validation, training, shuffle=False)
        samples = frozen_samples(root, split, partitions=("train", "val"))
        groups = prediction_groups(samples)
        results = {}
        for epoch in endpoints:
            if fixed:
                model.load_state_dict(load_file(checkpoints[epoch], device=str(device)))
            scores, predictions = _timed_validation(
                model, batches, criterion, device, config["evaluation"]
            )
            current_hash = weight_fingerprint(model.state_dict())
            if not fixed and current_hash != initial:
                raise RuntimeError("zero-update validation changed model weights")
            distribution = score_distribution(predictions)
            results[str(epoch)] = {
                "validation": scores,
                "score_distribution": distribution,
                "weights_sha256": current_hash,
                **(
                    {"checkpoint_file_sha256": file_hash(checkpoints[epoch])}
                    if fixed
                    else {}
                ),
            }
            write_private(
                root,
                f"{run_id}-epoch-{epoch}",
                prediction_payload(predictions, samples["val"], groups),
            )
            endpoint_dir = report_dir / f"epoch-{epoch}"
            endpoint_dir.mkdir()
            render_reports(endpoint_dir, [], scores, predictions)
            mlflow.log_metrics(
                {
                    **{
                        f"validation.{key}": value
                        for key, value in scores["metrics"].items()
                        if value is not None
                    },
                    **{
                        f"validation.{name}.{key}": value
                        for name, dist in distribution.items()
                        for key, value in dist.items()
                    },
                },
                step=epoch,
            )
        phase[0] = "reporting"
        usage = resources(root, torch, include_cuda=device.type == "cuda")
        provenance = {
            "git_commit": git(root, "rev-parse", "HEAD"),
            "git_branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(git(root, "status", "--porcelain")),
            "source_files": source,
            "environment": system,
            "cache_fingerprints": caches,
        }
        comparable = {
            **config,
            "training": {k: v for k, v in training.items() if k != "seed"},
        }
        result = {
            "status": "FINISHED",
            "run_id": run_id,
            "mlflow_run_id": mlflow_id,
            "diagnostic_type": protocol,
            "seed": seed,
            "data": data,
            "configuration": config,
            "endpoint_policy": policy,
            "configuration_sha256": fingerprint(config),
            "protocol_sha256": fingerprint(
                [comparable, policy, source, system, data, caches]
            ),
            "initial_weights_sha256": initial,
            "optimizer_steps": steps,
            "completed_epochs": len(history),
            "endpoints": results,
            "validation": results[str(endpoints[-1])]["validation"],
            "score_distribution": results[str(endpoints[-1])]["score_distribution"],
            "resources": usage,
            "execution_seconds": perf_counter() - begin,
            "provenance": provenance,
        }
        if permutation is not None:
            result["label_permutation"] = permutation
            write_json(report_dir / "training_history.json", history)
        mlflow.log_params(
            {
                "protocol_sha256": result["protocol_sha256"],
                "cache_fingerprints": str(caches),
                **{
                    key: provenance[key]
                    for key in ("git_commit", "git_branch", "git_dirty")
                },
            }
        )
        mlflow.log_metrics(
            {
                "execution_seconds": result["execution_seconds"],
                "total_optimizer_steps": steps,
                **{f"resource.{key}": value for key, value in usage.items()},
            }
        )
        write_json(report_dir / "summary.json", result)
        mlflow.log_artifacts(str(report_dir), artifact_path="reports")
    write_json(directory / "summary.json", result)
    return result
