# VISHGUARD experiment protocol

## Executed evidence through Phase 1.5

Phase 1 completed two two-call smoke extractions and four production extractions for text and audio on train and validation. The run IDs, encoder revisions, cache fingerprints, and measured resource use are recorded in [HANDOFF.md](HANDOFF.md#production-evidence). Phase 1.5 reran strict cache validation and checked the production cache and tracking file bytes before and after exact source restoration. Both test cache directories were absent. Model training, model selection, and held-out evaluation are pending.

The tree hashes below matched before and after reconciliation. Each hash is the SHA-256 of UTF-8 compact JSON mapping each relative POSIX path to that file's SHA-256, with keys sorted. The digest covers the index, shard metadata, and safetensors bytes.

| Production partition | Calls / shards | Before and after tree SHA-256 |
| --- | ---: | --- |
| Text train | 2,139 / 67 | `313a7d611c8bbbcdb3a9217dc6a3df47f19bdee288e55da8c282764b384756e4` |
| Text validation | 460 / 15 | `710f167c768b873acbdd94ddde2ee9934420ba150fa7d4429e432d6ca916f880` |
| Audio train | 2,139 / 67 | `7403e94d4ec836fe076365926a60896537c201a31cc27346fb1cef2d2e3bc5b6` |
| Audio validation | 460 / 15 | `b81c93e703c2fe149552afe6dffaedf140b29a08db95400e17cdc2b246893f4e` |

The six historical MLflow runs and local aggregate files also retained the same tree SHA-256, `e5285bdb88b88c8c004a1d4f91db6c2cdd3834c65cb9b18e05fd977aebe94c6d`. All ten split manifests, metadata, and reports matched their pre-change SHA-256 values and original DVC lock MD5s. The [decision record](DECISIONS.md#phase-15-source-provenance-reconciliation-2026-12-13) documents source recovery and remaining extraction-stage dependency drift.

## Approved RQ1 model comparison

Use Dataset v1 and frozen Split v2 with call-level alignment. The 2,139 training calls and 460 validation calls are shared across variants. Predict legitimate (`0`) or fraudulent (`1`) from the designated cached modalities. Use call IDs for joins and reporting only. Keep IDs, paths, language labels, and target-derived metadata out of predictor inputs. Preserve per-modality validity masks through aggregation and attention. [Split protocol](DATA_SPLITS.md) · [Architecture contract](ARCHITECTURE.md#phase-2-cached-feature-classifiers)

| Variant | Inputs |
| --- | --- |
| Concatenation fusion | Text and audio |
| Vector-valued gated fusion | Text and audio |
| Bidirectional cross-attention | Text and audio |
| Text-only control | Text |
| Audio-only control | Audio |

Phase 3 provides the shared runner and reporting workflow. The first research runs are manually authorized pilots, followed by the controlled matrix of all five variants with seeds **42, 123, 2024, 2025, 2026** for **25 runs**. Fit on training data. Use validation for model selection, early stopping, hyperparameter and threshold choices. Fix and record the evaluation and selection rules before the controlled runs. Compare like-for-like splits and report per-seed outcomes, spread across seeds, and language-specific behavior and coverage. [Training runbook](TRAINING_RUNBOOK.md)

## Executed Phase 2 verification (2026-12-13)

All 30 tests passed locally. All five variants passed synthetic CPU and CUDA forward/backward checks. Padding invariance held with uneven sequence lengths and altered padded values. Unimodal controls ignored the unused modality and produced no gradients for it. The real-cache check loaded and collated all 2,139 training and 460 validation calls in frozen order. Cross-shard sample batches produced finite logits for all five models. These are interface checks. Model training, optimizer updates, and predictive scoring remain pending.

| Variant | Trainable parameters |
| --- | ---: |
| Concatenation fusion | 271,361 |
| Vector-valued gated fusion | 287,873 |
| Bidirectional cross-attention | 536,321 |
| Text-only control | 123,521 |
| Audio-only control | 156,289 |

The existing strict CLI validated all four production caches. The model configuration left all four extraction fingerprints unchanged. The production tree hashes above, all three protected source hashes, and all ten frozen split artifact hashes matched their pre-Phase 2 values. The test cache directories remained absent.

## Tracking and held-out evaluation

Version the experimental inputs and outputs with DVC and record each attempt in MLflow. Use the local SQLite setup as described in [EXPERIMENT_TRACKING.md](EXPERIMENT_TRACKING.md) and keep model experiments distinct from the historical `VishGuard/FeatureExtraction` runs. Record the model variant, resolved architecture and training parameters, seed and determinism settings, Git commit and dirty state, dependency lock, hardware and software, dataset and manifest fingerprints, and exact cache origins. Log validation metrics, the chosen checkpoint and selection rule, timings, and aggregate diagnostics. Keep raw call content, embeddings, and credentials out of tracking payloads.

The 460 test calls are frozen for a separately authorized extraction and final evaluation pass after model and threshold selection. Report the final protocol, model versions, and test coverage with the results. RQ2 needs a separate cross-language protocol. RQ3 needs a perturbation and ASLC-448 transfer protocol with reconciled label mapping and modality coverage. The mixed-language RQ1 split and synthetic reference-transcript corpus do not establish unseen-speaker or real-call performance.

## Phase 3 implementation verification (2026-12-13)

- The 41-test suite passed under Python 3.13.12. All five architectures completed synthetic CPU and RTX 4060 CUDA optimizer updates in deterministic mode. Synthetic CPU gated training interrupted after epoch 1 and resumed through epoch 3 with exact final model, optimizer, scheduler and RNG states. Selected weights, best epoch and validation metrics matched the uninterrupted run. Isolated SQLite checks covered KILLED, FAILED and FINISHED attempts, continuation links, epoch steps, artifact uploads and sanitized failure metadata.
- Read-only plans strictly validated the applicable production shards for all five variants and reported 2,139 training and 460 validation calls each. The three fusion batches estimated at most 29,368,448 input tensor bytes, with 12,587,136 for text-only and 16,781,440 for audio-only. The five trainable parameter counts matched the Phase 2 table. These are structural and storage checks.
- SHA-256 checks before and after matched all four representation fingerprints and every production cache tree digest in the earlier table, all ten v1/v2 split artifacts, both DVC locks, `data.dvc` and the historical MLflow tree. Both test cache directories remained absent. The three protected source SHA-256 values are listed below.
- Ruff lint, formatting of changed Python files, uv lock consistency, and `git diff --check` passed. An unscoped formatting check flagged the three provenance-protected files. Default `dvc repro --dry` showed only current dataset and split stages. Feature DVC status showed the existing seven changed source dependencies in each stage. An isolated synthetic completed directory passed `dvc add --no-relink` and `dvc status`.

| Protected file | SHA-256 before and after |
| --- | --- |
| `src/features/encoders.py` | `773e1a6acbdd4bbd1276c559948af69d6c0e5ae5f9912fc7271deb26551a3e63` |
| `src/features/sequences.py` | `eab6206ef031f66c8140d4c2514f90bb28c96f0d954004082e15dfdee1d1b9dc` |
| `src/data/splits.py` | `cdfc354969cab48523ea4913830fab9dfacc741de58dd1f1c11759c052ea46d8` |

Production optimization, predictive scoring, pilot results, the controlled comparison and final evaluation remain pending. The synthetic resume check establishes equality on the tested CPU environment. GPU resume equality and cross-environment bitwise equality remain unverified.

## First concatenation pilot and Phase 4A

The separately authorized seed-42 concatenation pilot selected epoch 1 and stopped at epoch 8 after 536 optimizer updates. The validation confusion matrix was TN=229, FP=1, FN=0, TP=230 with macro F1 0.997826 and ROC-AUC 1.0. The French false positive could not be identified from the aggregate report because private predictions were disabled. The subsequent audit found exact train/validation separation by calls, transcript bytes, audio bytes and feature tensors. It found longer fraud scripts and recordings, label-associated vocabulary, and train/validation-only nearest transcript agreement with the true label for all 460 validation calls. These findings motivate shortcut diagnostics while direct target leakage through predictor inputs remains unconfirmed.

Phase 4A provides the two unimodal pilot commands, a separate validation-only checkpoint export, train-only classical baselines D03–D07, and five shuffled-label control seeds. The descriptive similarity analysis uses fixed cosine thresholds and leaves Frozen Split v2 intact. Production diagnostic training and predictive inference are pending manual execution. Review the diagnostic evidence before freezing or launching the controlled matrix. [Diagnostic protocol](DIAGNOSTICS.md)

## Phase 4B audit and Phase 4C protocol

The authorized Phase 4A diagnostics completed. The two unimodal pilots returned macro F1 0.997826 for text-only and 0.941302 for audio-only. Transcript length, audio duration and combined metadata returned 0.817170, 0.917352 and 0.965207. Character and word TF-IDF logistic regression returned 0.997826, and the hard-label nearest-neighbor baseline returned 1.0. The Phase 4B audit found no shuffled-target implementation defect. The five validation-selected shuffled controls averaged macro F1 0.599668 with sample SD 0.106941, and the audit identified checkpoint selection and residual label associations as limitations.

Phase 4C defines zero-update and 15-epoch shuffled controls that use a predeclared endpoint and true validation targets. Implementation verification uses synthetic fixtures only. Real Phase 4C execution and the controlled training matrix await manual authorization and review. [Fixed-protocol controls](DIAGNOSTICS.md#phase-4c-fixed-protocol-negative-controls)
