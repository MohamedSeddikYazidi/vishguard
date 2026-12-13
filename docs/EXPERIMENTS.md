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

Use Dataset v1 and frozen Split v2 with call-level alignment. The 2,139 training calls and 460 validation calls are shared across variants. Predict legitimate (`0`) or fraudulent (`1`) from the designated cached modalities. Use call IDs for joins and reporting only. Keep IDs, paths, language labels, and target-derived metadata out of predictor inputs. Preserve per-modality validity masks through aggregation and attention. [Split protocol](DATA_SPLITS.md) · [Architecture contract](HANDOFF.md#approved-phase-2-design-planned)

| Variant | Inputs |
| --- | --- |
| Concatenation fusion | Text and audio |
| Vector-valued gated fusion | Text and audio |
| Bidirectional cross-attention | Text and audio |
| Text-only control | Text |
| Audio-only control | Audio |

Phase 2 implements and verifies the model and batch interfaces. In Phase 3, run pilots before the controlled matrix of all five variants with seeds **42, 123, 2024, 2025, 2026** for **25 runs**. Fit on training data. Use validation only for model selection, early stopping, hyperparameter and threshold choices. Fix and record the evaluation and selection rules before the controlled runs. Compare like-for-like splits, report per-seed outcomes and spread across seeds, and report language-specific behavior and coverage where applicable.

## Tracking and held-out evaluation

Version the experimental inputs and outputs with DVC and record each attempt in MLflow. Use the local SQLite setup as described in [EXPERIMENT_TRACKING.md](EXPERIMENT_TRACKING.md) and keep model experiments distinct from the historical `VishGuard/FeatureExtraction` runs. Record the model variant, resolved architecture and training parameters, seed and determinism settings, Git commit and dirty state, dependency lock, hardware and software, dataset and manifest fingerprints, and exact cache origins. Log validation metrics, the chosen checkpoint and selection rule, timings, and aggregate diagnostics. Keep raw call content, embeddings, and credentials out of tracking payloads.

The 460 test calls are frozen for a separately authorized extraction and final evaluation pass after model and threshold selection. Report the final protocol, model versions, and test coverage with the results. RQ2 needs a separate cross-language protocol. RQ3 needs a perturbation and ASLC-448 transfer protocol with reconciled label mapping and modality coverage. The mixed-language RQ1 split and synthetic reference-transcript corpus do not establish unseen-speaker or real-call performance.
