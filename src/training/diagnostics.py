"""Manual Phase 4A diagnostics over the frozen development cohort."""

import argparse
import json
from statistics import mean, stdev
from time import perf_counter
from uuid import uuid4

import mlflow
from safetensors.torch import load_file
from sklearn import __version__ as sklearn_version

from src.data.cached_features import CachedFeatureDataset
from src.data.multimodal import frozen_samples
from src.data.splits import ROOT
from src.features.extract import file_hash
from src.features.settings import settings
from src.models.multimodal import build_model
from src.training.baselines import baseline_specs, evaluate_baseline
from src.training.checkpoint import check_run_id, write_json
from src.training.config import SEEDS, SHUFFLE_SEEDS, authorize, load_config, validate
from src.training.negative_controls import FIXED_SHUFFLE, ZERO_UPDATE, run_control
from src.training.predictions import save_predictions, write_private
from src.training.provenance import fingerprint
from src.training.reporting import render_reports
from src.training.reproducibility import device_for, loader, seed_execution
from src.training.runner import _criterion, _timed_validation, execute
from src.training.similarity import similarity_report
from src.training.tracking import track_attempt

OUTPUT = "artifacts/training"
EXPERIMENT = "VishGuard/Diagnostics"


def read(path):
    return json.loads(path.read_bytes())


def data_identity(root, split):
    path = root / split["output_dir"]
    return {
        "dataset_version": split["dataset_version"],
        "dataset_sha256": file_hash(root / split["dataset_path"]),
        "split_version": split["split_version"],
        "split_files": {
            file: file_hash(path / file)
            for file in ("train_ids.csv", "val_ids.csv", "split_metadata.json")
        },
    }


def _uri(root, extraction):
    return (
        "sqlite:///"
        + (root / extraction["tracking"]["uri"].removeprefix("sqlite:///"))
        .resolve()
        .as_posix()
    )


def _report(root, extraction, name, seed, data, config, operation):
    started = perf_counter()
    run_id = f"{name}-{uuid4().hex}"
    phase = ["diagnostic"]
    with track_attempt(
        _uri(root, extraction), EXPERIMENT, run_id, phase=phase
    ) as tracking_id:
        mlflow.log_params(
            {
                "diagnostic_type": name,
                "seed": seed,
                "dataset_sha256": data["dataset_sha256"],
                "split_version": data["split_version"],
                "train_manifest_sha256": data["split_files"]["train_ids.csv"],
                "validation_manifest_sha256": data["split_files"]["val_ids.csv"],
                "scikit_learn": sklearn_version,
                "configuration_sha256": fingerprint(config),
            }
        )
        measurements, predictions, preprocessing = operation(run_id)
        directory = root / OUTPUT / "diagnostics" / run_id
        directory.mkdir(parents=True, exist_ok=False)
        report_dir = directory / "reports"
        report_dir.mkdir()
        report = {
            "status": "FINISHED",
            "run_id": run_id,
            "mlflow_run_id": tracking_id,
            "diagnostic_type": name,
            "seed": seed,
            "data": data,
            "configuration": config,
            "preprocessing": preprocessing,
            "configuration_sha256": fingerprint(config),
        }
        phase[0] = "diagnostic_reporting"
        if predictions is None:
            report["similarity"] = measurements
            import matplotlib

            matplotlib.use("Agg")
            from matplotlib import pyplot as plt

            figure, axis = plt.subplots()
            try:
                thresholds = list(measurements["thresholds"])
                axis.bar(
                    thresholds,
                    [
                        measurements["thresholds"][key]["cross_pairs"]
                        for key in thresholds
                    ],
                )
                axis.set(
                    xlabel="Cosine similarity threshold", ylabel="Cross-partition pairs"
                )
                figure.tight_layout()
                figure.savefig(report_dir / "cross_partition_pairs.png", dpi=140)
            finally:
                plt.close(figure)
        else:
            report["validation"] = measurements
            render_reports(report_dir, [], measurements, predictions)
            if predictions.get("neighbors") is not None:
                write_private(
                    root,
                    run_id,
                    {"partition": "val", "nearest_neighbors": predictions["neighbors"]},
                )
            mlflow.log_metrics(
                {
                    **{
                        f"val.{key}": score
                        for key, score in measurements["metrics"].items()
                        if score is not None
                    },
                    **{
                        f"val.support.{key}": count
                        for key, count in measurements["support"].items()
                    },
                    **{
                        f"train.support.{key}": count
                        for key, count in measurements.get("train_support", {}).items()
                    },
                }
            )
        report["execution_seconds"] = perf_counter() - started
        mlflow.log_metric("execution_seconds", report["execution_seconds"])
        write_json(report_dir / "summary.json", report)
        mlflow.log_artifacts(str(report_dir), artifact_path="reports")
    write_json(directory / "summary.json", report)
    return report


def archived_checkpoint(root, run_id, data):
    check_run_id(run_id)
    run = root / OUTPUT / "completed" / run_id
    summary = read(run / "summary.json")
    config = validate(read(run / "reports/resolved_config.json"))
    checkpoint = read(run / "reports/best_checkpoint.json")
    provenance = read(run / "reports/environment.json")
    weights = run / "best.safetensors"
    expected = checkpoint["identity"]
    if (
        summary["run_id"] != run_id
        or summary["status"] != "FINISHED"
        or config["model"]["variant"] != "concat"
        or config["experiment"]["protocol"] != "pilot"
        or fingerprint(config) != summary["resolved_config_sha256"]
        or summary["best_epoch"] != checkpoint["epoch"]
        or fingerprint(config["model"]) != expected["model_sha256"]
        or any(expected["data"].get(key) != value for key, value in data.items())
        or file_hash(weights) != checkpoint["weights_sha256"]
        or file_hash(root / "src/models/multimodal.py")
        != provenance["source_files"]["src/models/multimodal.py"]
    ):
        raise ValueError(
            "published pilot configuration, checkpoint or provenance mismatch"
        )
    return config, checkpoint, weights


def export_checkpoint(root, run_id, extraction, split, data):
    config, checkpoint, weights = archived_checkpoint(root, run_id, data)
    output_config = {
        "source_run_id": run_id,
        "best_epoch": checkpoint["epoch"],
        "weights_sha256": checkpoint["weights_sha256"],
        "threshold": 0.5,
    }

    def score(export_id):
        key = checkpoint["identity"]["data"]
        dataset = CachedFeatureDataset("val", root=root)
        if dataset.cache_fingerprints != key["caches"]["val"]:
            raise ValueError("validation feature cache changed since the pilot")
        device = device_for(config["training"])
        seed_execution(config["training"], device)
        model = build_model(config["model"]).to(device)
        model.load_state_dict(load_file(weights, device=str(device)))
        validation, predictions = _timed_validation(
            model,
            loader(dataset, config["training"], shuffle=False),
            _criterion(config["training"], device),
            device,
            config["evaluation"],
        )
        save_predictions(root, export_id, predictions, split)
        return (
            validation,
            predictions,
            {
                "validation_only": True,
                "fit_partition": None,
                "cache_fingerprints": dataset.cache_fingerprints,
            },
        )

    report = _report(
        root,
        extraction,
        "checkpoint-export",
        config["training"]["seed"],
        data,
        output_config,
        score,
    )
    return {**report, "private_artifact": f"{OUTPUT}/private/{report['run_id']}.json"}


def compare_diagnostics(root):
    base = root / OUTPUT
    rows = []
    for path in (
        *sorted((base / "diagnostics").glob("*/summary.json")),
        *sorted((base / "completed").glob("*/summary.json")),
    ):
        summary = read(path)
        validation = summary.get("validation")
        if summary.get("status") != "FINISHED" or validation is None:
            continue
        if (
            "diagnostic_type" not in summary
            and read(path.parent / "reports/resolved_config.json")["experiment"][
                "protocol"
            ]
            != "pilot"
        ):
            continue
        if "data" in summary:
            identity = summary["data"]
        else:
            identity = read(path.parent / "reports/best_checkpoint.json")["identity"][
                "data"
            ]
        rows.append(
            {
                "run_id": summary["run_id"],
                "type": summary.get("diagnostic_type", summary.get("architecture")),
                "seed": summary["seed"],
                "shuffle_seed": summary.get("label_permutation", {}).get(
                    "shuffle_seed"
                ),
                "training_protocol": summary.get("protocol_sha256"),
                "configuration": summary.get(
                    "configuration_sha256", summary.get("config_sha256")
                ),
                "data": {
                    key: identity[key]
                    for key in ("dataset_sha256", "split_version", "split_files")
                },
                "validation_support": validation["support"],
                "metrics": validation["metrics"],
                "endpoint_policy": summary.get("endpoint_policy"),
                "score_distribution": summary.get("score_distribution"),
                "endpoint_metrics": {
                    epoch: endpoint["validation"]["metrics"]
                    for epoch, endpoint in summary.get("endpoints", {}).items()
                },
            }
        )
    grouped = {}
    for row in rows:
        cohort = fingerprint(row["data"])
        grouped.setdefault(cohort, []).append(row)
    result = {}
    for cohort, outcomes in grouped.items():
        totals = {}
        negative = {}
        for row in outcomes:
            if row["type"] == "shuffled_training_labels":
                key = f"{row['seed']}:{row['training_protocol']}"
                totals.setdefault(key, {}).setdefault(row["shuffle_seed"], []).append(
                    row
                )
            if row["type"] in {"shuffled_training_labels", ZERO_UPDATE, FIXED_SHUFFLE}:
                is_zero = row["type"] == ZERO_UPDATE
                key = (
                    row["type"],
                    row["training_protocol"],
                    None if is_zero else row["seed"],
                )
                seed = row["seed"] if is_zero else row["shuffle_seed"]
                negative.setdefault(key, {}).setdefault(seed, []).append(row)
        controls = {}
        for key, by_seed in totals.items():
            duplicates = [
                seed for seed, attempts in by_seed.items() if len(attempts) > 1
            ]
            if duplicates:
                controls[key] = {"duplicate_shuffle_seeds": duplicates}
                continue
            scores = [
                attempts[0]["metrics"]["macro_f1"] for attempts in by_seed.values()
            ]
            controls[key] = {
                "seeds": sorted(by_seed),
                "macro_f1_mean": mean(scores),
                "macro_f1_sample_sd": stdev(scores) if len(scores) > 1 else None,
            }
        result[cohort] = {
            "runs": outcomes,
            "shuffled_macro_f1_by_training_protocol": controls,
            "negative_controls": [
                {
                    **negative_control_summary(kind, protocol, by_seed),
                    "fixed_training_seed": training_seed,
                }
                for (kind, protocol, training_seed), by_seed in negative.items()
            ],
        }
    return result


def negative_control_summary(kind, protocol, by_seed):
    result = {"type": kind, "protocol_sha256": protocol, "exploratory": True}
    duplicates = [seed for seed, attempts in by_seed.items() if len(attempts) > 1]
    if duplicates:
        return {**result, "duplicate_seeds": sorted(duplicates)}

    def describe(values):
        present = [value for value in values if value is not None]
        return {
            "by_seed": dict(zip(sorted(by_seed), values, strict=True)),
            "n": len(present),
            "mean": mean(present) if present else None,
            "sample_sd": stdev(present) if len(present) > 1 else None,
            "min": min(present) if present else None,
            "max": max(present) if present else None,
        }

    rows = [by_seed[seed][0] for seed in sorted(by_seed)]
    result["endpoint_policy"] = (
        rows[0]["endpoint_policy"] or "historical_validation_selected"
    )
    result["primary_metrics"] = {
        name: describe([row["metrics"].get(name) for row in rows])
        for name in ("macro_f1", "roc_auc", "loss", "brier_score", "accuracy")
    }
    result["primary_score_dispersion"] = {
        signal: {
            stat: describe(
                [
                    (row["score_distribution"] or {}).get(signal, {}).get(stat)
                    for row in rows
                ]
            )
            for stat in ("min", "max", "population_sd")
        }
        for signal in ("probabilities", "logits")
    }
    return result


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    commands = app.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--kind", default="all")
    baseline.add_argument("--seed", type=int, default=42)
    baseline.add_argument("--execute", action="store_true")
    export = commands.add_parser("export")
    export.add_argument("--run-id", required=True)
    export.add_argument("--execute", action="store_true")
    shuffle = commands.add_parser("shuffle")
    shuffle.add_argument(
        "--shuffle-seed", choices=SHUFFLE_SEEDS, required=True, type=int
    )
    shuffle.add_argument("--training-seed", type=int, default=42)
    shuffle.add_argument("--execute", action="store_true")
    zero = commands.add_parser(ZERO_UPDATE, aliases=["zero-update"])
    zero.add_argument("--seed", choices=SEEDS, required=True, type=int)
    zero.add_argument("--execute", action="store_true")
    fixed = commands.add_parser(FIXED_SHUFFLE, aliases=["fixed-shuffle"])
    fixed.add_argument("--shuffle-seed", choices=SHUFFLE_SEEDS, required=True, type=int)
    fixed.add_argument("--execute", action="store_true")
    similarity = commands.add_parser("similarity")
    similarity.add_argument("--log", action="store_true")
    similarity.add_argument("--execute", action="store_true")
    commands.add_parser("compare")
    return app


def dispatch(args, root=ROOT):
    command = args.command
    command = {"zero-update": ZERO_UPDATE, "fixed-shuffle": FIXED_SHUFFLE}.get(
        command, command
    )
    if command == "compare":
        return compare_diagnostics(root)
    authorize("diagnostic_shuffle" if command == "shuffle" else command, args.execute)
    params = root / "params.yaml"
    if command == "shuffle":
        config = load_config(params, architecture="concat", seed=args.training_seed)
        config["experiment"] = {
            "protocol": "diagnostic_shuffle",
            "shuffle_seed": args.shuffle_seed,
        }
        return execute(root, config, command="train", execute_flag=args.execute)
    extraction, split = settings(params)
    data = data_identity(root, split)
    if command in {ZERO_UPDATE, FIXED_SHUFFLE}:
        return run_control(
            root,
            command,
            seed=getattr(args, "seed", 42),
            shuffle_seed=getattr(args, "shuffle_seed", None),
            execute_flag=args.execute,
            split=split,
            data=data,
            uri=_uri(root, extraction),
        )
    if command == "export":
        return export_checkpoint(root, args.run_id, extraction, split, data)
    samples = frozen_samples(root, split, partitions=("train", "val"))
    if command == "similarity":
        if not args.log:
            return similarity_report(samples)
        authorize("similarity_log", args.execute)
        return _report(
            root,
            extraction,
            "similarity",
            0,
            data,
            {"thresholds": [0.90, 0.85, 0.80, 0.75]},
            lambda _: (
                similarity_report(samples),
                None,
                {"fit_partition": "train_and_validation", "use": "descriptive_only"},
            ),
        )
    configs = baseline_specs(root / "configs/diagnostics.yaml")
    if args.kind != "all" and args.kind not in configs:
        raise ValueError("unknown diagnostic baseline")
    if not 0 <= args.seed <= 2**32 - 1:
        raise ValueError("invalid diagnostic seed")
    results = []
    for name, spec in configs.items():
        if args.kind in ("all", name):
            results.append(
                _report(
                    root,
                    extraction,
                    name,
                    args.seed,
                    data,
                    spec,
                    lambda _, spec=spec: evaluate_baseline(samples, spec, args.seed),
                )
            )
    return results


def main():
    app = parser()
    args = app.parse_args()
    try:
        result = dispatch(args)
    except (ValueError, RuntimeError) as error:
        app.exit(
            1,
            f"diagnostic blocked ({type(error).__name__}): check authorization, configuration and frozen artifacts\n",
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
