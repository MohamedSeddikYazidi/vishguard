# Decisions

## Dataset split v1 (2026-12-12)

Use call-level VISHGUARD manifests grouped by normalized transcript similarity at cosine 0.90, with deterministic per-class allocation and a frozen held-out test partition. Keep ASLC-448 separate for RQ3 transfer evaluation. This prevents detected duplicate transcript leakage while preserving one split for RQ1 model comparisons. It does not establish speaker or template independence because those relationship IDs are unavailable. See [DATA_SPLITS.md](DATA_SPLITS.md) for evidence, configuration, and limitations.

## Dataset v1, Split v2 (2026-12-12)

Adopt cosine 0.85 for a separately versioned call-level split after reviewing the 13 v1 crossing components. The 163 direct additional links have high token and character alignment, supporting conservative grouping of plausible script variants. No model scores informed the threshold. Preserve Split v1 under `configs/splits/v1.yaml` and DVC stages; use root `params.yaml` for Split v2. The source Dataset v1, ratios, seed, and modality alignment remain unchanged. This decision reduces detected transcript leakage but does not establish speaker, campaign, or source-template independence. See [DATA_SPLITS.md](DATA_SPLITS.md) for aggregate evidence and version comparison.

## Python environment for frozen splits (2026-12-12)

Use uv with `pyproject.toml`, `.python-version`, and `uv.lock` as the single dependency declaration and resolved lock. Pin Python 3.13.12 and the direct split-library versions recorded in v1/v2 metadata. Include DVC S3 support; keep Ruff and notebook packages in development/EDA groups. The former `requirements-split.txt` was removed after a clean uv environment passed tests and both split validations. Forced DVC reproduction under that environment preserved all ten frozen artifact hashes. PyTorch, Transformers, audio, and GPU stacks remain future decisions. See [ENVIRONMENT.md](ENVIRONMENT.md).

## Phase 1 foundation (2026-12-12)
Pin encoder metadata revisions and select the official PyTorch CUDA 12.8 wheel index for the local RTX 4060. Keep model loading opt-in and batch size 1 provisional. Implementation is incomplete; production is not approved. See MULTIMODAL_ARCHITECTURE.md.

## Phase 1 continuation (2026-12-13)

Use four text windows and one audio chunk per forward pass initially. Publish only verified caches and keep resumable shards outside final DVC outputs. Record each attempt in local SQLite. Require explicit authorization for pretrained smoke inference, production extraction, and separate test access. Validate real encoder behavior and peak VRAM with the manual smoke protocol before production.
