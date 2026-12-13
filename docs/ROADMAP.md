# Roadmap

## Current verified state (2026-12-13)

Dataset v1 now has two versioned call-level splits. Split v1 at 0.90 remains archived with its original artifact hashes; Split v2 at 0.85 is the current RQ1 protocol after aggregate review of the additional similarity links. Both contain 2,139 training, 460 validation, and 460 test calls; all 3,059 source calls are accounted for. DVC stages reproduce both locally. See [DATA_SPLITS.md](DATA_SPLITS.md).

The uv environment is defined by `pyproject.toml`, `.python-version`, and `uv.lock`. The Windows `.venv` passed a synthetic CUDA check. Cross-machine bitwise reproducibility remains unverified. See [ENVIRONMENT.md](ENVIRONMENT.md).

- **Phase 1 complete.** The pinned text and audio encoders produced two smoke caches and four production train and validation caches. DVC records the production outputs and local MLflow records all six extraction runs. [Handoff](HANDOFF.md#production-evidence)
- **Phase 1.5 complete for cache consumption.** Exact source restoration cleared strict cache validation and root DVC drift. Historical feature lock dependency drift remains deferred. Cache bytes, original fingerprints, and frozen split hashes were preserved. [Decision record](DECISIONS.md#phase-15-source-provenance-reconciliation-2026-12-13)
- **Phase 2 complete.** The cached-feature dataset, dynamic masking, and five model variants passed synthetic CPU/CUDA contract checks and train/validation cache loading, collation, and forward checks. [Implemented design](ARCHITECTURE.md#phase-2-cached-feature-classifiers)
- **Phase 3 infrastructure implemented.** The shared train and validation runner includes deterministic loading, checkpoint resume, aggregate reports, MLflow and opt-in DVC publication. Manually authorized pilots and the later five-variant, five-seed controlled comparison remain pending. [Training runbook](TRAINING_RUNBOOK.md)

## Next research work

- **Phase 4C negative controls.** The Phase 4A diagnostics and the Phase 4B audit are complete. Manually run the zero-update and fixed-epoch controls, and review them separately from the historical controls before proceeding to controlled experiments. [Diagnostic protocol](DIAGNOSTICS.md#phase-4c-fixed-protocol-negative-controls)

- Audit source generation and audio provenance for shared templates, speaker identities, and noise assets; revise the split protocol if related calls still cross partitions.
- Define a separate RQ2 leave-one-language-out protocol.
- Define ASLC-448 label mapping and text/audio coverage for RQ3 transfer evaluation.
- Keep the test partition unused during model selection. No model training or held-out evaluation has been run here.
