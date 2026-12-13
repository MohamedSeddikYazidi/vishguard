"""Log scalar and aggregate research artifacts through local MLflow."""

from contextlib import contextmanager
from logging import getLogger
from pathlib import Path

import mlflow

from src.tracking.local import filtered, tracking
from src.training.provenance import fingerprint


@contextmanager
def track_attempt(uri, experiment, name, *, previous_id=None, phase):
    if not uri.startswith("sqlite:///") or not Path(uri[10:]).is_absolute():
        raise ValueError("training tracking requires an absolute local SQLite URI")
    if mlflow.active_run() is not None:
        raise RuntimeError("training requires an independent MLflow run")
    with tracking(uri, experiment, name, independent=True) as active:
        try:
            if previous_id:
                client = mlflow.MlflowClient()
                mlflow.set_tag("continuation_of_run_id", previous_id)
                if client.get_run(previous_id).info.status == "RUNNING":
                    client.set_terminated(previous_id, status="KILLED")
            yield active.info.run_id
        except BaseException as exc:
            try:
                mlflow.set_tags(
                    {"failure_type": type(exc).__name__, "failure_phase": phase[0]}
                )
            except Exception as tracking_error:  # noqa: BLE001 - preserve original failure
                getLogger(__name__).warning(
                    "Could not record failure tags (%s)", type(tracking_error).__name__
                )
            raise


def log_setup(config, provenance, identity, modalities, parameters, run_id):
    params = {
        key: identity[key]
        for key in (
            "architecture",
            "config_sha256",
            "model_sha256",
            "training_sha256",
            "implementation_sha256",
        )
    }
    for group, values in config.items():
        params.update({f"{group}.{key}": str(value) for key, value in values.items()})
    params.update(
        run_identity=run_id,
        resolved_config_sha256=fingerprint(config),
        parameters=parameters,
        modalities=",".join(modalities),
        **filtered(
            provenance,
            {"git_commit", "git_branch", "git_dirty", "uv_lock_sha256", "dvc_exp_rev"},
        ),
    )
    data = provenance["data"]
    params.update(
        filtered(
            data,
            {"dataset_version", "dataset_sha256", "split_version", "cache_version"},
        )
    )
    for key in ("split_files", "encoder_revisions"):
        params.update({f"{key}.{name}": value for name, value in data[key].items()})
    for partition, per_modality in data["caches"].items():
        params.update(
            {
                f"cache.{partition}.{modality}": value
                for modality, value in per_modality.items()
            }
        )
    system = provenance["environment"]
    params.update(python=system["python"])
    params.update(
        {f"dependency.{name}": value for name, value in system["versions"].items()}
    )
    params.update(
        {f"hardware.{key}": value for key, value in system["hardware"].items()}
    )
    params.update(
        {
            f"determinism.{key}": str(value)
            for key, value in provenance["determinism"].items()
        }
    )
    mlflow.log_params(params)


def log_epoch(row):
    metrics = {}
    for partition in ("train", "val"):
        result = row[partition]
        metrics.update(
            {
                f"{partition}.{key}": value
                for key, value in result["metrics"].items()
                if value is not None
            }
        )
        metrics.update(
            {
                f"{partition}.{key}": value
                for key, value in filtered(
                    result,
                    {
                        "seconds",
                        "data_loading_seconds",
                        "samples_per_second",
                        "samples",
                        "optimizer_steps",
                        "gradient_norm_before_clipping",
                        "gradient_norm_max",
                        "clipping_frequency",
                    },
                ).items()
            }
        )
    metrics.update(
        learning_rate=row["learning_rate"],
        global_optimizer_steps=row["global_optimizer_steps"],
        epoch_seconds=row["epoch_seconds"],
    )
    metrics.update(
        {f"resource.{key}": value for key, value in row["resources"].items()}
    )
    mlflow.log_metrics(metrics, step=row["epoch"])


def log_shuffle(permutation, training_seed):
    mlflow.log_params(
        {
            "diagnostic_type": "shuffled_training_labels",
            "training_seed": training_seed,
            **permutation,
        }
    )


def log_completed(report_dir, summary, checkpoint):
    mlflow.log_metrics(
        {
            f"best.val.{key}": value
            for key, value in summary["validation"]["metrics"].items()
            if value is not None
        },
        step=summary["best_epoch"],
    )
    mlflow.set_tags(
        {
            "best_weights_sha256": checkpoint["weights_sha256"],
            "best_weights_path": checkpoint["weights_path"],
            "stop_reason": summary["stop_reason"],
        }
    )
    # Reports is a dedicated directory containing generated aggregate files only.
    mlflow.log_artifacts(str(report_dir), artifact_path="reports")


def publication_failed(uri, attempt_id):
    client = mlflow.MlflowClient(tracking_uri=uri)
    try:
        client.set_terminated(attempt_id, status="FAILED")
        client.set_tag(attempt_id, "failure_phase", "publication")
    except Exception as error:  # noqa: BLE001 - preserve the publication error
        getLogger(__name__).warning(
            "Could not finalize publication failure (%s)", type(error).__name__
        )
