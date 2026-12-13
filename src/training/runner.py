"""Shared lifecycle for authorized experiments and validation reports."""

import json
import os
import shutil
from time import perf_counter
from uuid import uuid4

import psutil
import torch

from src.data.cached_features import CachedFeatureDataset
from src.features.extract import file_hash
from src.features.settings import MODELS, settings
from src.models.multimodal import build_model
from src.tracking.local import resources
from src.training.checkpoint import (
    best_path,
    check_run_id,
    lease,
    read_latest,
    restore_best,
    save_best,
    save_latest,
    selection,
    write_json,
)
from src.training.config import EXPERIMENTS, authorize, required_modalities, validate
from src.training.engine import (
    diagnostics,
    synchronize,
    train_one_epoch,
    validate_epoch,
)
from src.training.predictions import save_predictions
from src.training.provenance import execution_provenance, fingerprint
from src.training.reporting import render_reports
from src.training.reproducibility import (
    device_for,
    loader,
    restore_rng,
    rng_state,
    seed_execution,
)
from src.training.shuffled_labels import ShuffledTrainingLabels
from src.training.tracking import (
    log_completed,
    log_epoch,
    log_setup,
    log_shuffle,
    publication_failed,
    track_attempt,
)

OUTPUT = "artifacts/training"


def model_summary(config, model):
    return {
        "architecture": config["model"]["variant"],
        "model": config["model"],
        "modalities": list(required_modalities(model.variant)),
        "parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "modules": str(model),
    }


def datasets_for(root, config):
    modalities = required_modalities(config["model"]["variant"])
    return {
        partition: CachedFeatureDataset(partition, root=root, modalities=modalities)
        for partition in ("train", "val")
    }


def plan(root, config, device):
    model = build_model(config["model"])
    summary = model_summary(config, model)
    extraction, split = settings(root / "params.yaml")
    datasets = datasets_for(root, config)
    train = config["training"]
    positions = extraction["extraction"]["maximum_positions"]
    per_position = sum(
        4 * MODELS[modality][2] + 1 for modality in summary["modalities"]
    )
    return {
        **summary,
        "seed": train["seed"],
        "batch_size": train["batch_size"],
        "max_epochs": train["max_epochs"],
        "device": str(device),
        "maximum_batch_tensor_bytes": train["batch_size"]
        * (positions * per_position + 4),
        "samples": {partition: len(dataset) for partition, dataset in datasets.items()},
        "dataset_version": split["dataset_version"],
        "split_version": split["split_version"],
        "dataset_sha256": file_hash(root / split["dataset_path"]),
        "cache_fingerprints": {
            partition: dataset.cache_fingerprints
            for partition, dataset in datasets.items()
        },
        "experiment": EXPERIMENTS[config["experiment"]["protocol"]],
        "latest": f"{OUTPUT}/work/<run-id>/latest.pt",
        "best": f"{OUTPUT}/work/<run-id>/best-<epoch>.safetensors",
        "completed": f"{OUTPUT}/completed/<run-id>",
        "private_predictions": f"{OUTPUT}/private/<run-id>.json"
        if config["evaluation"]["save_private_predictions"]
        else None,
    }


def _criterion(training, device):
    weight = training["positive_weight"]
    return torch.nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(weight, device=device) if weight is not None else None,
    )


def _timed_validation(model, batches, criterion, device, evaluation):
    generator = batches.generator
    state = generator.get_state()
    try:
        return validate_epoch(
            model, batches, criterion, device, threshold=evaluation["threshold"]
        )
    finally:
        generator.set_state(state)


def execute(root, config, *, command, execute_flag, run_id=None):
    shuffled = config["experiment"]["protocol"] == "diagnostic_shuffle"
    authorize("diagnostic_shuffle" if shuffled else command, execute_flag)
    validate(config)
    if command not in {"train", "resume", "validate"}:
        raise ValueError("unsupported execution command")
    started = perf_counter()
    training = config["training"]
    device = device_for(training)
    seed_execution(training, device)
    model = build_model(config["model"]).to(device)
    details = model_summary(config, model)
    if run_id is None:
        if command != "train":
            raise ValueError("resume and validate require a training run ID")
        run_id = f"{model.variant}-{training['seed']}-{fingerprint(config)[:12]}-{uuid4().hex}"
    elif command == "train":
        raise ValueError("new training runs generate their own identity")
    check_run_id(run_id)
    work = root / OUTPUT / "work" / run_id
    completed = root / OUTPUT / "completed" / run_id
    if command == "train":
        work.mkdir(parents=True, exist_ok=False)
    if not work.is_dir() or work.is_symlink():
        raise ValueError("training run workspace does not exist")
    with lease(work):
        if command == "resume" and completed.exists():
            raise ValueError("training run is already complete")
        begin_data = perf_counter()
        extraction, split = settings(root / "params.yaml")
        datasets = datasets_for(root, config)
        if shuffled:
            datasets["train"] = ShuffledTrainingLabels(
                datasets["train"], config["experiment"]["shuffle_seed"]
            )
        batches = {
            key: loader(value, training, shuffle=key == "train")
            for key, value in datasets.items()
        }
        data_seconds = perf_counter() - begin_data
        provenance, identity, protocol = execution_provenance(
            root, config, device, datasets, extraction, split
        )
        if shuffled:
            permutation = datasets["train"].provenance
            provenance["label_permutation"] = permutation
            identity["label_permutation"] = permutation
        criterion = _criterion(training, device)
        state = read_latest(work, identity) if command != "train" else None
        if command == "validate":
            restore_best(work, model, state["best"], device)
            validation, _ = _timed_validation(
                model, batches["val"], criterion, device, config["evaluation"]
            )
            return {
                "run_id": run_id,
                "best_epoch": state["best"]["epoch"],
                "validation": validation,
            }
        database = (
            root / extraction["tracking"]["uri"].removeprefix("sqlite:///")
        ).resolve()
        context = {
            "root": root,
            "work": work,
            "completed": completed,
            "run_id": run_id,
            "uri": "sqlite:///" + database.as_posix(),
            "started": started,
            "data_seconds": data_seconds,
            "details": details,
            "provenance": provenance,
            "identity": identity,
            "protocol": protocol,
            "split": split,
        }
        return _fit(context, config, model, batches, criterion, device, state)


def _fit(context, config, model, batches, criterion, device, state):
    work, completed, run_id = (context[key] for key in ("work", "completed", "run_id"))
    training, evaluation = config["training"], config["evaluation"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=training["max_epochs"]
        )
        if training["scheduler"] == "cosine"
        else None
    )
    history, best, previous = [], None, None
    steps, prior_total, checkpoint_seconds = 0, 0.0, 0.0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        history, best, steps = state["history"], state["best"], state["global_steps"]
        prior_total, checkpoint_seconds = (
            state["elapsed_seconds"],
            state["checkpoint_seconds"],
        )
        previous = state["mlflow_run_id"]
        attempt = work / "attempt.json"
        if attempt.exists():
            previous = json.loads(attempt.read_bytes())["mlflow_run_id"]

    experiment = EXPERIMENTS[config["experiment"]["protocol"]]
    phase = ["tracking_setup"]
    boundary_rng = state["rng"] if state is not None else rng_state(device, batches)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    peak = state["peak"] if state is not None else {}
    psutil.cpu_percent()

    with track_attempt(
        context["uri"], experiment, run_id, previous_id=previous, phase=phase
    ) as attempt_id:
        write_json(work / "attempt.json", {"mlflow_run_id": attempt_id})
        log_setup(
            config,
            context["provenance"],
            context["identity"],
            context["details"]["modalities"],
            context["details"]["parameters"],
            run_id,
        )
        if "label_permutation" in context["provenance"]:
            log_shuffle(context["provenance"]["label_permutation"], training["seed"])
        restore_rng(boundary_rng, device, batches)

        for epoch in range(len(history) + 1, training["max_epochs"] + 1):
            if best is not None and best["counter"] >= training["patience"]:
                break
            epoch_started = perf_counter()
            phase[0] = "training"
            learning_rate = optimizer.param_groups[0]["lr"]
            train_stats = train_one_epoch(
                model,
                batches["train"],
                criterion,
                optimizer,
                device,
                clip=training["gradient_clip_norm"],
                threshold=evaluation["threshold"],
            )
            steps += train_stats["optimizer_steps"]
            phase[0] = "validation"
            val_stats, _ = _timed_validation(
                model, batches["val"], criterion, device, evaluation
            )
            best, improved = selection(
                best, epoch, val_stats["metrics"], training["improvement_tolerance"]
            )
            if scheduler is not None:
                scheduler.step()
            observed = resources(work, torch, include_cuda=device.type == "cuda")
            observed["disk_used_bytes"] = shutil.disk_usage(work).used
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                if key in observed:
                    peak[key] = max(peak.get(key, 0), observed[key])
            phase[0] = "checkpointing"
            begin_checkpoint = perf_counter()
            if improved:
                best["weights_sha256"] = save_best(work, model, epoch)
            row = {
                "epoch": epoch,
                "train": train_stats,
                "val": val_stats,
                "learning_rate": learning_rate,
                "global_optimizer_steps": steps,
                "resources": observed,
            }
            history.append(row)
            boundary_rng = rng_state(device, batches)
            checkpoint_seconds += perf_counter() - begin_checkpoint
            row["epoch_seconds"] = perf_counter() - epoch_started
            begin_latest = perf_counter()
            save_latest(
                work,
                {
                    "format": 1,
                    "identity": context["identity"],
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()
                    if scheduler is not None
                    else None,
                    "history": history,
                    "best": best,
                    "global_steps": steps,
                    "rng": boundary_rng,
                    "mlflow_run_id": attempt_id,
                    "peak": peak,
                    "elapsed_seconds": prior_total
                    + perf_counter()
                    - context["started"],
                    "checkpoint_seconds": checkpoint_seconds,
                },
            )
            checkpoint_seconds += perf_counter() - begin_latest
            # Log after the durable boundary. The history in latest.pt remains
            # canonical if an interruption happens during metric submission.
            phase[0] = "tracking_epoch"
            log_epoch(row)
            restore_rng(boundary_rng, device, batches)

        phase[0] = "final_validation"
        restore_best(work, model, best, device)
        with diagnostics(model, evaluation["attention_batches"]) as diagnosis:
            validation, predictions = _timed_validation(
                model, batches["val"], criterion, device, evaluation
            )
        synchronize(device)
        final_resources = resources(work, torch, include_cuda=device.type == "cuda")
        final_resources["disk_used_bytes"] = shutil.disk_usage(work).used
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            if key in final_resources:
                peak[key] = max(peak.get(key, 0), final_resources[key])
        stop = (
            "early_stopping"
            if best["counter"] >= training["patience"]
            else "max_epochs"
        )
        summary = {
            **{
                key: context["identity"][key]
                for key in ("architecture", "config_sha256")
            },
            "resolved_config_sha256": fingerprint(config),
            "run_id": run_id,
            "mlflow_run_id": attempt_id,
            "status": "FINISHED",
            "protocol_sha256": context["protocol"],
            "seed": training["seed"],
            "validation": validation,
            "best_epoch": best["epoch"],
            "stop_reason": stop,
            "completed_epochs": len(history),
            "optimizer_steps": steps,
            "training_seconds": sum(row["train"]["seconds"] for row in history),
            "validation_seconds": sum(row["val"]["seconds"] for row in history)
            + validation["seconds"],
            "data_loading_seconds": context["data_seconds"]
            + validation["data_loading_seconds"]
            + sum(
                row[key]["data_loading_seconds"]
                for row in history
                for key in ("train", "val")
            ),
            "checkpointing_seconds": checkpoint_seconds,
            "parameters": context["details"]["parameters"],
            "cache_fingerprints": context["identity"]["data"]["caches"],
            "peak_allocated_bytes": peak.get("peak_allocated_bytes"),
            "peak_reserved_bytes": peak.get("peak_reserved_bytes"),
        }
        if "label_permutation" in context["provenance"]:
            summary["diagnostic_type"] = "shuffled_training_labels"
            summary["label_permutation"] = context["provenance"]["label_permutation"]
            summary["data"] = context["identity"]["data"]
        phase[0] = "reporting"
        completed.parent.mkdir(parents=True, exist_ok=True)
        stage = work / f"publish-{attempt_id}"
        stage.mkdir()
        report_dir = stage / "reports"
        report_dir.mkdir()
        checkpoint = {
            **best,
            "weights_path": f"{OUTPUT}/completed/{run_id}/best.safetensors",
            "identity": context["identity"],
        }
        shutil.copyfile(best_path(work, best), stage / "best.safetensors")
        render_reports(report_dir, history, validation, predictions)
        summary["execution_seconds"] = prior_total + perf_counter() - context["started"]
        for name, value in {
            "resolved_config": config,
            "environment": context["provenance"],
            "model": context["details"],
            "history": history,
            "best_checkpoint": checkpoint,
            "summary": summary,
            "diagnostics": diagnosis,
            "resources": {
                "final_sample": final_resources,
                "measured_cuda_peaks": peak,
                "epoch_samples": [
                    {"epoch": row["epoch"], **row["resources"]} for row in history
                ],
            },
        }.items():
            write_json(report_dir / f"{name}.json", value)
        write_json(stage / "summary.json", summary)
        if evaluation["save_private_predictions"]:
            save_predictions(context["root"], run_id, predictions, context["split"])
        log_completed(report_dir, summary, checkpoint)
    try:
        os.replace(stage, completed)
    except OSError:
        publication_failed(context["uri"], attempt_id)
        raise
    return summary
