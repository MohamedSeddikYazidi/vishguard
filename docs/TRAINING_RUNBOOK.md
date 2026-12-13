# VISHGUARD Phase 3 training runbook

The shared runner uses the existing model factory and strictly validated Dataset v1 / Frozen Split v2 train and validation feature caches. It supports `concat`, `gated`, `cross_attention`, `text_only`, and `audio_only`. Controls open only the required cache modality. The runner verifies frozen source and manifest provenance, then supplies FP32 tensors and boolean validity masks to the model. Call IDs and languages stay in the batch metadata. The development CLI exposes only train and validation. Final test feature extraction and evaluation require a later, separately authorized protocol.

## Configuration and preflight

`params.yaml` retains the Phase 1 extraction and Phase 2 model settings and adds the following blocks.

| Block | Settings |
| --- | --- |
| `model` | Factory variant, projection dimension, two classifier widths, dropout, attention heads and attention feed-forward dimension |
| `training` | `device: cuda` or `cpu`, `cpu_fallback: false`, `precision: float32`, `seed: 42`, `deterministic: true`, `batch_size: 32`, `max_epochs: 50`, AdamW at `0.001` with `0.0001` weight decay, `loss: BCEWithLogitsLoss`, `positive_weight: null`, `gradient_clip_norm: 1.0`, `patience: 7`, `monitor: macro_f1`, `improvement_tolerance: 1e-8`, `scheduler: disabled`, `num_workers: 0`, `train_partition: train`, `shuffle_train: true` |
| `evaluation` | `partition: val`, `shuffle: false`, `threshold: 0.5`, `attention_batches: 0`, `save_private_predictions: false` |
| `experiment` | `protocol: pilot` maps to `VishGuard/PilotExperiments`. `controlled` maps to `VishGuard/RQ1/FusionComparison` and accepts seeds 42, 123, 2024, 2025 and 2026. `VishGuard/FinalEvaluation` and `VishGuard/ComparativeAnalysis` are reserved for future protocols. |

An explicit positive BCE class weight and an epoch-based cosine scheduler are available for future protocol revisions. The default pilot uses unweighted loss and a fixed learning rate. FP32 is the only supported precision. When deterministic execution is enabled, cuBLAS must have a supported workspace setting before CUDA initialization. Unsupported deterministic operations fail the run. Independent DataLoader seeds preserve sample order across variants for the same training seed. Worker seeds derive from the loader seed. The split seed remains 42. Hardware, drivers, runtime versions, deterministic flags and source hashes are recorded. Exact reproducibility across environments is unverified.

Run from the repository root in PowerShell. Plans hash and strictly validate the selected caches and report sample counts, parameter count, device, fingerprints, output locations and an upper bound for input tensors, masks and labels. That estimate excludes activations, parameters, optimizer state and GPU workspace.

```powershell
uv run --no-sync python -m src.training.cli config-check
uv run --no-sync python -m src.training.cli preflight
uv run --no-sync python -m src.training.cli model-summary --architecture cross_attention
$architectures = 'concat', 'gated', 'cross_attention', 'text_only', 'audio_only'
foreach ($architecture in $architectures) {
    uv run --no-sync python -m src.training.cli dry-run --architecture $architecture --seed 42 --protocol pilot
    if ($LASTEXITCODE -ne 0) { throw "Dry run failed for $architecture" }
}
```

## Manually authorized pilot

Run one seed-42 pilot per architecture. Review those runs before freezing the controlled protocol. The later controlled matrix contains 25 paired architecture and seed combinations. Keep independent attempt directories when retrying.

```powershell
$env:VISHGUARD_TRAIN_EXECUTE = '1'
try {
    foreach ($architecture in 'concat', 'gated', 'cross_attention', 'text_only', 'audio_only') {
        uv run --no-sync python -m src.training.cli train --architecture $architecture --seed 42 --protocol pilot --execute
        if ($LASTEXITCODE -ne 0) { throw "Pilot failed for $architecture" }
    }
} finally {
    Remove-Item Env:VISHGUARD_TRAIN_EXECUTE
}
```

## Metrics and model selection

Fraudulent is the positive class (1) and legitimate is class 0. Predict fraud when sigmoid(logit) is at least 0.5. BCE operates directly on logits and averages individual sample losses, including the short last batch. Threshold-independent metrics use probabilities. Every epoch computes metrics from all processed samples. Validation checks exact frozen order, IDs, labels and languages before reporting.

| Metric | Definition |
| --- | --- |
| Accuracy, balanced accuracy | Correct fraction, and mean of fraud recall and specificity |
| Macro F1, weighted F1, fraud F1 | Equal-weight mean of the two class F1 values, support-weighted mean, and F1 of class 1 |
| Fraud precision, fraud recall | TP / (TP + FP), and TP / (TP + FN) |
| Specificity, false positive rate | TN / (TN + FP), and FP / (TN + FP) |
| ROC-AUC, average precision | Area under the receiver operating characteristic curve, and recall-weighted precision over score thresholds |
| Brier score | Mean squared probability error |
| Confusion matrix | TN, FP, FN and TP, with observed classes as rows and predicted classes as columns |

Undefined metrics use JSON `null` with a reason. Balanced accuracy, macro F1, ROC-AUC and average precision require both observed classes under this protocol. Fraud precision is unavailable if there are zero predicted fraud calls. Fraud F1 is unavailable when actual and predicted fraud support are both zero. Arabic, English and French each include total and per-class support, confusion counts, metrics and any unavailability reasons.

Selection prefers a validation macro F1 improvement exceeding the tolerance. Within the tolerance, validation BCE must decrease by more than the tolerance. If both tie, the original epoch stays selected. Each non-improving epoch increments the counter. At seven consecutive non-improvements by default, stop after that epoch. A validation partition with undefined macro F1 fails selection. The final validation report uses restored best weights.

## Checkpoint and resume

`artifacts/training/work/<run-id>/latest.pt` is atomically replaced after an epoch. It contains model, optimizer, optional scheduler, selection history and counters, global optimizer step, RNG and loader states, completed epoch, configuration, source and input fingerprints, and prior MLflow run identity. Epoch-specific best safetensors are immutable after the corresponding epoch commits and are verified by SHA-256 on restore. Only load a local runner-created checkpoint in the matching workspace. The resume command checks the architecture, model, training and validation protocol, implementation, environment and cache identities before restoring state. Private prediction persistence may change because it affects reporting only. An interruption before the first durable epoch requires a new run. Resume repeats a partially processed epoch from the previous boundary.

Use the exact original architecture, seed and protocol. Pick its run directory under `artifacts/training/work`. The continuation uses the same local run identity and a new linked MLflow attempt. History in the checkpoint and the final aggregate report covers all committed epochs. Each MLflow attempt logs only the epochs it executes. If an interruption occurs between checkpoint commit and metric logging, the final history still includes that checkpointed epoch.

```powershell
$runId = '<run-id-from-artifacts/training/work>'
$architecture = 'gated'
$env:VISHGUARD_TRAIN_EXECUTE = '1'
try {
    uv run --no-sync python -m src.training.cli resume --run-id $runId --architecture $architecture --seed 42 --protocol pilot --execute
    if ($LASTEXITCODE -ne 0) { throw 'Resume failed' }
    uv run --no-sync python -m src.training.cli validate --run-id $runId --architecture $architecture --seed 42 --protocol pilot --execute
} finally {
    Remove-Item Env:VISHGUARD_TRAIN_EXECUTE
}
```

`validate` is optional and re-scores the best weights on validation using the original workspace. To inspect recorded results without recomputation, use the completed run's `summary.json`.

## Tracking, artifacts and comparison

The runner writes to the existing local SQLite database directly. MLflow must be available for an experiment to proceed. Handled failures and interruptions use FAILED and KILLED, with exception class and phase only. A hard kill can leave an attempt RUNNING until the next continuation. Local aggregate artifacts include resolved settings, source and environment provenance, model summary, epoch history, learning curves, confusion matrix, ROC and precision-recall curves, calibration, subgroup results, selection, resource observations and diagnostics.

Gate mean, population standard deviation, quantiles and near-endpoint fractions describe gate behavior. They offer no causal evidence about modality importance. Optional cross-attention diagnostics sample at most four final-validation batches and summarize attention entropy and maximum mass over valid queries in each direction. They do not establish transcript/audio alignment. Private prediction output is off by default. If enabled, keep the ignored `artifacts/training/private` folder on a user-restricted local volume. The call-level results stay outside uploaded or DVC-versioned reports. [Prediction export schema](DIAGNOSTICS.md#private-predictions-and-archived-checkpoint-export)

Training throughput and phase timing use CUDA synchronization. Training and validation phase durations include loader waits, which are also recorded separately. System utilization, temperature and memory use are epoch-end samples. CUDA allocation and reservation peaks are measured by PyTorch and accumulated across attempts where checkpoint evidence exists. Total time covers the recorded run through final report generation. A forced interruption can omit work after the last durable timing measurement. Timing does not estimate unseen production performance.

```powershell
uv run --no-sync mlflow server --backend-store-uri sqlite:///mlruns-local/mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. Compare selected completed runs using their directories. Pick one attempt for each architecture and seed. Output includes per-run costs and metrics, per-architecture mean and sample standard deviation, and differences on common seeds. Different protocol fingerprints require explicit separation. A changed cache fingerprint for the same modality and partition is rejected within each protocol.

```powershell
$runA = 'artifacts/training/completed/<first-completed-run-id>'
$runB = 'artifacts/training/completed/<second-completed-run-id>'
uv run --no-sync python -m src.training.cli compare $runA $runB
```

## Opt-in DVC publication

After a successful run, version its individual completed directory with DVC. It contains best model weights, aggregate metadata, an input dependency manifest and the metric summary. The dependency manifest records the actual model, code, environment lock, dataset, split, and cache hashes used by the run. DVC stores the model bytes and metrics. MLflow stores the weights path and checksum plus sanitized review artifacts. Runs can optionally record a DVC experiment revision supplied by the caller. This checkout uses an explicit post-run artifact publication workflow, with no training stage for `dvc exp run` to execute. Staging and resumable state stay outside completed output paths.

```powershell
$runId = '<completed-run-id>'
$completed = "artifacts/training/completed/$runId"
uv run --no-sync dvc add --no-relink $completed
uv run --no-sync dvc status "$completed.dvc"
```

Default `dvc repro` continues to address the root split pipeline. The historical feature pipeline remains under its explicit targets. Training and model settings stay outside extraction identities. No production pilot, controlled training, or predictive validation results are recorded in the Phase 3 implementation verification. The corpus uses synthetic voices and reference transcripts, and this protocol does not establish real-call, unseen-speaker, template-level or cross-language generalization. Final group-aware statistics and the held-out test protocol are future work.
