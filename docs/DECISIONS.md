# Decisions

## Dataset split v1 (2026-12-12)

Use call-level VISHGUARD manifests grouped by normalized transcript similarity at cosine 0.90, with deterministic per-class allocation and a frozen held-out test partition. Keep ASLC-448 separate for RQ3 transfer evaluation. This prevents detected duplicate transcript leakage while preserving one split for RQ1 model comparisons. It does not establish speaker or template independence because those relationship IDs are unavailable. See [DATA_SPLITS.md](DATA_SPLITS.md) for evidence, configuration, and limitations.

## Dataset v1, Split v2 (2026-12-12)

Adopt cosine 0.85 for a separately versioned call-level split after reviewing the 13 v1 crossing components. The 163 direct additional links have high token and character alignment, supporting conservative grouping of plausible script variants. No model scores informed the threshold. Preserve Split v1 under `configs/splits/v1.yaml` and DVC stages; use root `params.yaml` for Split v2. The source Dataset v1, ratios, seed, and modality alignment remain unchanged. This decision reduces detected transcript leakage but does not establish speaker, campaign, or source-template independence. See [DATA_SPLITS.md](DATA_SPLITS.md) for aggregate evidence and version comparison.

## Python environment for frozen splits (2026-12-12)

Use uv with `pyproject.toml`, `.python-version`, and `uv.lock` as the single dependency declaration and resolved lock. Pin Python 3.13.12 and the direct split-library versions recorded in v1/v2 metadata. Include DVC S3 support and keep Ruff and notebook packages in development and EDA groups. The former `requirements-split.txt` was removed after a clean uv environment passed tests and both split validations. Forced DVC reproduction under that environment preserved all ten frozen artifact hashes. The multimodal stack was selected during Phase 1. See [ENVIRONMENT.md](ENVIRONMENT.md).

## Phase 1 foundation (2026-12-12)
The foundation pinned encoder metadata revisions and selected the official PyTorch CUDA 12.8 wheel index for the local RTX 4060. Model loading was opt-in and batch size one was provisional. The continuation updated those batch settings and recorded the authorization requirements for production. See [MULTIMODAL_ARCHITECTURE.md](MULTIMODAL_ARCHITECTURE.md).

## Phase 1 continuation (2026-12-13)

Use four text windows and one audio chunk per forward pass initially. Publish only verified caches and keep resumable shards outside final DVC outputs. Record each attempt in local SQLite. Require explicit authorization for pretrained smoke inference, production extraction, and separate test access. Validate real encoder behavior and peak VRAM with the manual smoke protocol before production.

## Phase 1.5 source provenance reconciliation (2026-12-13)

Restore the exact extraction-time encoder and sequence source bytes and retain the existing strict validator. Ruff 0.17.4 applied to the recovered blobs produced the committed `0f8175e` files byte for byte. Both historical and formatted files are UTF-8 without a BOM, with LF line endings only and identical comments. Normalizing line endings leaves the differences intact. The formatting changed wrapping, spacing, and optional parentheses and trailing commas. Python ASTs and function instructions match. The formatted encoder module adds import-time `NOP` instructions and changes source locations. This comparison supports exact restoration without a claim of cross-platform runtime equivalence.

| Source | Original Git blob | Extraction-time SHA-256 | Formatted SHA-256 at `0f8175e` | Original → formatted bytes / LF lines |
| --- | --- | --- | --- | --- |
| `src/features/encoders.py` | `97724729bb103c40e0b60429fdaa9d1979eee29d` | `773e1a6acbdd4bbd1276c559948af69d6c0e5ae5f9912fc7271deb26551a3e63` | `497c41bcfaff154dc6e74a807bad4b26d9148c9548bf5a7a3d13837e08bc8b8b` | 6,465 / 139 → 7,031 / 196 |
| `src/features/sequences.py` | `bee84bb7fa7ef2ae74e7b37fb2c1d8748e7bf3d2` | `eab6206ef031f66c8140d4c2514f90bb28c96f0d954004082e15dfdee1d1b9dc` | `ec8e490ad4c4259e8ddd8b27a3797101093dcb0a5c13fa970ee76e593734abe2` | 1,393 / 35 → 1,478 / 46 |

Restore `src/data/splits.py` from blob `abdc1519b625b8c4bf36408782093742a579016c` as well. It matches the locked MD5 `ca03a5d0fe0eb82239ac5dc62b1f2f7a` and the formatted file has the same AST and compiled instructions. This clears root DVC dependency drift with all frozen assignments and reports intact. Git had system-level `core.autocrlf=true`, an unset `core.eol`, and no applicable attributes. Pin LF for these three files in `.gitattributes` and exclude only these paths from the Ruff formatting hook. Lint still applies. Keep these paths out of ad hoc formatting runs while they anchor these artifacts.

The four feature stages still report seven modified source dependencies. Git blobs matching the lock were recovered for `src/features/{cache,extract,operations,settings}.py`, `src/data/multimodal.py`, and `src/tracking/local.py`. Their ASTs match the current files. The original `src/features/cli.py` bytes for locked MD5 `98828f3e77406b614817c68e404cc639` were unavailable in the local Git and DVC objects checked, so its exact diff is unverified. DVC reported dependency drift only. Preserve both original lockfiles and all feature cache files and MLflow runs. The feature DVC lock remains historical evidence and the strict cache validator is the Phase 2 consumption gate.

If the team later reviews the CLI difference and approves adopting the verified outputs under the current orchestration, use the following supported metadata operation from the repository root. Record it as metadata adoption and retain the original lock as historical evidence. Verify strict validation, output tree hashes, and DVC status around the operation. Phase 1.5 left this decision open.

```powershell
$featureStages = @(
    'configs/features/dvc.yaml:extract@text-train'
    'configs/features/dvc.yaml:extract@audio-train'
    'configs/features/dvc.yaml:extract@text-val'
    'configs/features/dvc.yaml:extract@audio-val'
)
uv run --no-sync dvc commit --force --no-relink $featureStages
```

## Phase 2 cache consumption and model contract (2026-12-13)

Use the shared frozen call join and the Phase 1 strict validator to open train and validation caches. Check selected source hashes and both production completion indexes at dataset creation. Read tensors by call ID from the validated immutable shards. Phase 1 extraction still checks transcript sidecars. Phase 2 uses the checked annotation transcript hashes and streams WAV hashes without decoding. Models receive only tensors and validity masks, while the batch carries labels and logging metadata separately.

## Phase 3 selection, identity and publication (2026-12-13)

Use one FP32 runner for all five cached-feature architectures and a fixed validation threshold of 0.5. Select on validation macro F1, then BCE, then earliest epoch, with a tolerance of 1e-8 and a default patience of seven epochs. Use a distinct seeded sampler and retain the training RNG states at each completed epoch. Resumption uses a local restricted PyTorch state file, SHA-256-checked best safetensors and a linked MLflow attempt. Model and training identity remain independent of extraction configuration.

Publish a completed run directory with an explicit `dvc add`. The directory's dependency manifest captures resolved parameters, implementation and lock hashes, frozen dataset and split identity, and the applicable cache hashes. The artifact directory contains aggregate metrics and the selected safetensors. Keeping publication outside the reproduction graph protects in-progress checkpoints from DVC output cleanup and prevents stale feature-stage reproduction. The two existing DVC YAML files and lockfiles retain their earlier scope and history. [Runbook](TRAINING_RUNBOOK.md)

Use a top-level `model` section in `params.yaml` for model settings, with concatenation as the default for construction. This default does not represent model selection. All variants return a raw `[B]` binary logit. Use masked mean pooling and form the two cross-attention directions from the same pre-attention inputs. Architecture settings stay outside cache identity. Phase 2 preserved the seven-path feature DVC drift and left the historical lock untouched. The reusable call join refactor changed an already stale dependency, `src/data/multimodal.py`.

## Phase 4A diagnostic separation (2026-12-13)

Fit classical preprocessing only on the frozen training cohort and keep shuffled labels in a training-only dataset view. Track diagnostic attempts under `VishGuard/Diagnostics`. Keep identifying predictions outside completed runs. The frozen artifacts contain aggregate grouping statistics and no original per-call group map. Private exports derive versioned component IDs from the frozen train and validation transcripts at cosine 0.85. Document the different IDF scope and leave the original split and pilot untouched. [Diagnostic protocol](DIAGNOSTICS.md)

## Phase 4C predeclared negative-control endpoints (2026-12-13)

Use separate zero-update and fixed-epoch control identifiers in the diagnostic experiment. The fixed control verifies every shuffled target before optimization, saves epochs 1, 3 and 15, and delays validation until all training is complete. Epoch 15 is primary. Preserve the historical validation-selected controls as their own comparison group. [Phase 4C protocol](DIAGNOSTICS.md#phase-4c-fixed-protocol-negative-controls)
