# Roadmap

## Current verified state (2026-12-12)

Dataset v1 now has two versioned call-level splits. Split v1 at 0.90 remains archived with its original artifact hashes; Split v2 at 0.85 is the current RQ1 protocol after aggregate review of the additional similarity links. Both contain 2,139 training, 460 validation, and 460 test calls; all 3,059 source calls are accounted for. DVC stages reproduce both locally. See [DATA_SPLITS.md](DATA_SPLITS.md).

The uv environment is now defined by `pyproject.toml`, `.python-version`, and `uv.lock`. A clean `.venv` passed the existing test suite, Ruff, both text EDA notebooks, both split validations, and forced DVC reproduction with all frozen artifact hashes unchanged. A second clean environment was recreated from the final lock and passed imports and tests. See [ENVIRONMENT.md](ENVIRONMENT.md). Cross-machine and GPU reproducibility remain unverified.

## Next research work

- Audit source generation and audio provenance for shared templates, speaker identities, and noise assets; revise the split protocol if related calls still cross partitions.
- Define a separate RQ2 leave-one-language-out protocol.
- Define ASLC-448 label mapping and text/audio coverage for RQ3 transfer evaluation.
- Keep the test partition unused during model selection. No model training or held-out evaluation has been run here.

Phase 1 has a verified synthetic CUDA path and mocked extraction workflow. The next research step is to manually run both pinned encoder smoke tests and review their outputs and VRAM use. See [MULTIMODAL_ARCHITECTURE.md](MULTIMODAL_ARCHITECTURE.md) for the commands.
