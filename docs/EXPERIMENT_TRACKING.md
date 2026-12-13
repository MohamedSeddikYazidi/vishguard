# Experiment tracking

## Phase 1 extraction

Extraction uses persistent SQLite at `mlruns-local/mlflow.db` and aggregates under `mlruns-local/artifacts`. Each attempt gets its own run in `VishGuard/FeatureExtraction`. The run records whether a staging cache was present and how many shards it reused. Successful runs are marked FINISHED, errors FAILED, and a handled Ctrl+C KILLED. An externally terminated process can leave a run marked RUNNING.

Parameters record Git state, dataset and manifest hashes, encoder revisions, lockfile and configuration hashes, package versions, device, and extraction settings. Metrics sampled after each shard include counts, throughput, elapsed time, and available CPU, RAM, disk and CUDA measurements. Reports include aggregate sequence length percentiles, feature validation, and a resource summary. GPU temperature and utilization depend on NVIDIA-SMI availability. Log payloads are built from known configuration and aggregate fields. Transcripts, audio, embeddings, credentials, and exception messages are excluded.

Run these commands from the repository root in PowerShell to open the local UI manually.

```powershell
New-Item -ItemType Directory -Force mlruns-local | Out-Null
uv run --no-sync mlflow server --backend-store-uri sqlite:///mlruns-local/mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Extraction can write directly to SQLite without the server.

Production runs log seconds for model loading, preprocessing, synchronized inference, compression, serialization and cache validation, plus total elapsed time through completion checks. Model loading can include checkpoint acquisition. Inference chunks per second uses only newly encoded chunks and timed forwards. End-to-end new calls per second includes setup and cache work. Reused shards contribute to completion counts. The disk budget and free-space measurements are saved in `disk-preflight.json` for new extraction attempts.

## Phase 3 classifier experiments

Classifier attempts use `VishGuard/PilotExperiments` or `VishGuard/RQ1/FusionComparison` in the same SQLite setup. Parameters include resolved settings, source and environment fingerprints, train/validation cache provenance, seed and parameter count. `train.*` and `val.*` metrics use epoch steps. `best.val.*` identifies the restored checkpoint result. `resource.*` combines epoch-end samples with explicitly named CUDA peaks. Continuations link to the preceding attempt and preserve prior histories in the checkpoint and final reports. MLflow receives aggregate plots and summaries and a checksum reference to the DVC-versionable best weights. See the [training runbook](TRAINING_RUNBOOK.md) for startup and manual execution commands.
