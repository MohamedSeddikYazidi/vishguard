"""Explicit MLflow lifecycle with an allowlist for safe structured fields."""

from contextlib import contextmanager
from pathlib import Path
from subprocess import SubprocessError, run


def filtered(values, allowed):
    return {
        k: v
        for k, v in values.items()
        if k in allowed and isinstance(v, (str, int, float, bool))
    }


@contextmanager
def tracking(uri, experiment, name, enabled=True, *, independent=False):
    if not enabled:
        yield None
        return
    import mlflow

    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    try:
        client = mlflow.MlflowClient()
        existing = client.get_experiment_by_name(experiment)
        if existing is None:
            database = Path(uri.removeprefix("sqlite:///"))
            artifacts = (database.parent / "artifacts").resolve().as_uri()
            experiment_id = client.create_experiment(
                experiment, artifact_location=artifacts
            )
        else:
            experiment_id = existing.experiment_id
        if independent:
            # An explicit run ID prevents MLflow from reusing MLFLOW_RUN_ID.
            created = client.create_run(experiment_id, run_name=name)
            active = mlflow.start_run(run_id=created.info.run_id)
        else:
            active = mlflow.start_run(run_name=name, experiment_id=experiment_id)
        try:
            yield active
        except KeyboardInterrupt:
            mlflow.end_run("KILLED")
            raise
        except BaseException:
            mlflow.end_run("FAILED")
            raise
        else:
            mlflow.end_run("FINISHED")
    finally:
        mlflow.set_tracking_uri(previous)


def resources(directory, torch, *, include_cuda=True):
    import psutil

    metrics = {
        "cpu_pct": psutil.cpu_percent(),
        "ram_bytes": psutil.virtual_memory().used,
        "disk_free_bytes": psutil.disk_usage(str(directory)).free,
    }
    if include_cuda and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        metrics.update(
            vram_used_bytes=total - free,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        try:
            sample = run(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            for key, value in zip(
                ("gpu_pct", "gpu_temperature_c"), sample.stdout.strip().split(",")
            ):
                try:
                    metrics[key] = float(value)
                except ValueError:
                    pass
        except (OSError, SubprocessError):
            pass
    return metrics
