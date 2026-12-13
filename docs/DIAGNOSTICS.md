# VISHGUARD Phase 4A diagnostic protocol

The seed-42 concatenation pilot finished after eight epochs and 536 updates. Its selected epoch was 1, with 459/460 correct, macro F1 0.997826, and ROC-AUC 1.0. The audit reproduced confusion-derived metrics and identified one French false positive. The pilot disabled private prediction persistence, so its call and exact probability could not be identified. No direct target leakage was found in the predictor inputs. The audit found no exact transcript, waveform, or embedding duplicates crossing train and validation. Each validation transcript's closest training transcript shared its label and language. Median validation transcript length was 43 legitimate versus 59 fraudulent words. Median audio duration was 16.62 versus 26.88 seconds. Urgency and account-blocking terms were class-associated. Synthetic script style, recording duration and similarity between transcript families remain plausible shortcuts.

## Diagnostic hypotheses and settings

All classifiers use the frozen 2,139 train and 460 validation call IDs. Fraudulent maps to 1. Probabilistic classification uses a score of at least 0.5. The classical configurations are in [configs/diagnostics.yaml](../configs/diagnostics.yaml).

| ID | Fixed inputs and estimator |
| --- | --- |
| D01 / D02 | Text-only and audio-only cached-feature pilots, seed 42, with private validation exports |
| D03 | Recomputed normalized whitespace word count and logistic regression |
| D04 | WAV header duration and logistic regression |
| D05 | Combined transcript word count, character count, audio duration, sampling rate and channel count. The character, sampling-rate and channel controls each run alone. D03 and D04 provide the other single-feature controls. |
| D06 | Training-only character TF-IDF with n-grams 3–5 and nearest training transcript by cosine similarity. Exact ties select the lowest normalized-transcript SHA-256, then the first frozen position for identical transcripts. Zero-similarity and tie counts are reported. |
| D07 | Word TF-IDF with n-grams 1–2 and character TF-IDF with n-grams 3–5 as separate logistic regressions. |
| Shuffled controls | Concatenation with training seed 42 and independent label-permutation seeds 101, 211, 307, 401 and 503 |

Metadata columns come only from the normalized script or WAV header. IDs, filenames, paths and annotation target-adjacent fields are excluded from feature matrices. Metadata means and scales, vocabulary, and smoothed IDF are fitted on training data only. TF-IDF uses L2 normalization. Logistic regression uses L2 regularization with `C=1.0`, `lbfgs`, and at most 2,000 iterations. D06 reports nearest cosine quantiles and neighbor class and language agreement, with probability-dependent metrics set to unavailable. Per-call nearest-neighbor matches and scores stay in the private directory. Shared metrics include class support and per-language results.

The shuffled control permutes the train labels in memory while preserving support. Validation labels and cached representations are unchanged. Each attempt records the training seed, shuffle seed, and SHA-256 of the ordered assignment from destination call IDs to source-label call IDs. The shared trainer applies the same checkpoint selection schedule with true validation labels, which can inflate the selected null result relative to a fixed epoch. Compare both the logged first-epoch and selected metrics.

## Private predictions and archived checkpoint export

Private exports contain call ID, a deterministic transcript component ID, language, true label, raw logit, fraud probability, and predicted label. The writer validates unique membership, labels, and exact validation manifest order, and checks finite, consistent scores. Files are under Git-ignored `artifacts/training/private/` and excluded from MLflow and completed DVC outputs. Use a user-restricted local volume.

The frozen split retains manifests and aggregate group statistics. It has no original per-call component map. The export's component field uses the explicit group protocol `split-v2-train-val-char-3-5-cosine-0.85-v1`. This computes components from the frozen development cohort only, and hashes each component's sorted member IDs. It can therefore differ from the historical corpus-wide grouping. The export command checks the archived config, unchanged model implementation, checkpoint checksum, dataset and manifest fingerprints, and validation cache identity. It loads the published safetensors in inference mode. It writes its own diagnostic run and private file outside the original pilot directory.

## Similarity sensitivity

The descriptive analysis fits character TF-IDF on the train and validation transcripts together. This fit is specific to the audit and separate from the training-only D06 and D07 preprocessors. Thresholds use cosine similarity with a numerical tolerance of `1e-12`.

| Threshold | Cross-partition pairs | Validation calls involved | Crossing components |
| ---: | ---: | ---: | ---: |
| 0.90 | 0 | 0 | 0 |
| 0.85 | 2 | 1 | 1 |
| 0.80 | 105 | 29 | 14 |
| 0.75 | 204 | 50 | 25 |

All detected pairs at these thresholds agree on class and language. The nearest similarity median is 0.4264 and the maximum is 0.8520. This descriptive check uses the existing frozen manifests and leaves the held-out partition sealed. The historical corpus-wide fit reported zero component overlap at 0.85. The change in IDF scope changes boundary pairs.

## Manual PowerShell commands

Run these separately from the repository root. The first two commands are unimodal pilots in `VishGuard/PilotExperiments`. Baselines, archived checkpoint export, and shuffled-label controls use `VishGuard/Diagnostics`.

```powershell
$env:VISHGUARD_TRAIN_EXECUTE = '1'
try {
    uv run --no-sync python -m src.training.cli train --architecture text_only --seed 42 --protocol pilot --private-predictions --execute
    if ($LASTEXITCODE -ne 0) { throw 'Text-only pilot failed' }
    uv run --no-sync python -m src.training.cli train --architecture audio_only --seed 42 --protocol pilot --private-predictions --execute
    if ($LASTEXITCODE -ne 0) { throw 'Audio-only pilot failed' }
} finally {
    Remove-Item Env:VISHGUARD_TRAIN_EXECUTE
}
```

```powershell
$env:VISHGUARD_DIAGNOSTIC_EXECUTE = '1'
try {
    uv run --no-sync python -m src.training.diagnostics export --run-id concat-42-952aa1f5eadb-bd1ba5c5fe7048139838d52dabb34112 --execute
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint export failed' }
    uv run --no-sync python -m src.training.diagnostics baseline --kind all --seed 42 --execute
    if ($LASTEXITCODE -ne 0) { throw 'Classical baseline failed' }
    foreach ($seed in 101, 211, 307, 401, 503) {
        uv run --no-sync python -m src.training.diagnostics shuffle --training-seed 42 --shuffle-seed $seed --execute
        if ($LASTEXITCODE -ne 0) { throw "Shuffled control failed for seed $seed" }
    }
} finally {
    Remove-Item Env:VISHGUARD_DIAGNOSTIC_EXECUTE
}
```

Run a single classical configuration by replacing `all` with its YAML key. The descriptive analysis can return JSON without tracking. To log it, use `similarity --log --execute` with `VISHGUARD_DIAGNOSTIC_EXECUTE=1`. Comparison reads completed local aggregates and groups them by development data fingerprints. Duplicate shuffled attempts require review before an aggregate is usable.

```powershell
uv run --no-sync python -m src.training.diagnostics similarity
uv run --no-sync python -m src.training.diagnostics compare
```

## Review before the controlled matrix

1. Verify complete support, fixed threshold, identical frozen manifests and consistent scoring. Resolve the prior French false positive using the local archive export.
2. Review the shuffled-label distribution across all five predeclared seeds. Investigate persistent above-chance discrimination or isolated extreme results before using the genuine comparisons.
3. Compare text-only and audio-only pilots against the simple baselines. Inspect class and language results, local high-similarity pairs, and performance grouped by transcript length and audio duration. High baseline performance supports a shortcut hypothesis and does not prove label leakage.
4. Draft a separately authorized robustness protocol using development calls only. Review a stricter 0.80 transcript graph and template provenance where available, keep connected components intact, and stratify language and label when feasible. Predeclare the grouping rule before scoring and compare results on a secondary validation cohort with matched length and duration strata. Shared synthetic voices and missing source-template or recording ancestry limit interpretation. This proposal does not change Frozen Split v2 or authorize a held-out evaluation.

## Phase 4C fixed-protocol negative controls

Phase 4B reproduced all five historical label permutations and checkpoint selections. Their validation-selected mean macro F1 was 0.599668, compared with 0.333333 at epoch 1 and 0.459474 at epoch 3. Some fixed epochs still ranked validation calls well despite probability bins near 0.5. The controlled comparison stays paused pending review of the two controls below.

| Protocol | Seeds | Primary endpoint | Secondary endpoints |
| --- | --- | --- | --- |
| `zero_update` | Initialization seeds 42, 123, 2024, 2025, 2026 | Epoch 0 | None |
| `fixed_epoch_shuffled_labels` | Initialization seed 42. Permutation seeds 101, 211, 307, 401, 503 | Epoch 15 | Epochs 1 and 3 |

Both controls initialize concatenation independently for each run. The initial fingerprint hashes sorted tensor names, dtypes, shapes and little-endian tensor byte hashes. Zero-update evaluation does not create an optimizer or load a checkpoint. It reads validation feature shards only. Frozen train transcripts are used solely with validation transcripts to derive the private export's documented group identifiers.

The fixed control uses the approved FP32 AdamW settings and batch size 32 for exactly 15 epochs. It verifies each batch against the declared call-ID-to-shuffled-label assignment before the optimizer step and verifies full membership per epoch. The record includes the number of verified targets and batches, a digest of their ordered assignments, the label permutation fingerprint, original and shuffled class counts, agreement and associations with language, word count and duration. The model writes checkpoints at epochs 1, 3 and 15. It opens validation features and loads those checkpoints for scoring only after the last optimizer update. The 2,139-call production train manifest implies 67 batches per epoch and 1,005 updates. Fixed-shuffle results report the predeclared epoch-15 endpoint.

Both protocols keep the fraud threshold at 0.5, save call-level predictions only under `artifacts/training/private/`, and track aggregate metrics, probability and logit quantiles and dispersion, configuration, source and cache provenance, and resource snapshots in `VishGuard/Diagnostics`. The comparison groups results by cohort, protocol and compatible provenance, with mean and sample standard deviation over seeds. Historical validation-selected controls have no saved individual probability or logit distribution. These summaries are exploratory and provide no formal significance test.

### Manual PowerShell commands

```powershell
$env:VISHGUARD_DIAGNOSTIC_EXECUTE = '1'
try {
    foreach ($seed in 42, 123, 2024, 2025, 2026) {
        uv run --no-sync python -m src.training.diagnostics zero-update --seed $seed --execute
        if ($LASTEXITCODE -ne 0) { throw "Zero-update control failed for $seed" }
    }
    foreach ($seed in 101, 211, 307, 401, 503) {
        uv run --no-sync python -m src.training.diagnostics fixed-shuffle --shuffle-seed $seed --execute
        if ($LASTEXITCODE -ne 0) { throw "Fixed-epoch control failed for $seed" }
    }
} finally {
    Remove-Item Env:VISHGUARD_DIAGNOSTIC_EXECUTE
}
uv run --no-sync python -m src.training.diagnostics compare
```

### Proposed development-only robustness benchmark

Use a separately versioned supplementary development benchmark and preserve Split v2 for the existing experiments. Form transcript connected components at cosine 0.80 using the development cohort, review boundary pairs before scoring, and keep whole components on one side. Predeclare allocation and report class and language support at the call and component levels. Use the full new validation cohort as the primary benchmark. On existing Split v2, the 0.80 audit found 105 direct crossing pairs involving 29 validation calls and 14 components. A new group allocation could affect more calls through indirect connections.

Use duration matching in two-second bins within language as an exploratory stress test. Repeat with joint duration and ten-word bins. On the existing validation cohort, these matching rules cap retention at 36 calls (Arabic 2, English 16, French 18) and 32 calls (Arabic 2, English 12, French 18) before grouping constraints. Record the retained and excluded class, language and component counts on the eventual supplementary cohort. Matching changes the evaluation population and yields sparse subgroups. Compare the metadata and TF-IDF baselines on the full and matched cohorts, and report lexical-marker slices without choosing them from model scores.

The corpus lacks per-call speaker, source-template and TTS provenance. Transcript disjointness reduces measured similarity across the split, while template and speaker independence remain unverified. Split v2, the production caches and the held-out partition are outside this proposal. The larger permutation experiment remains a design for separate review.
