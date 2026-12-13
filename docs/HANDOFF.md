# VISHGUARD engineering handoff

Snapshot date: 2026-12-13. Phase 1 production extraction completed locally for training and validation. Phase 1.5 restored the original representation source bytes and verified the production caches. Phase 2 model and dataset implementation is pending. See [EXPERIMENTS.md](EXPERIMENTS.md) for the approved experiment protocol.

## Project and workspace

VISHGUARD researches whether lexical and acoustic evidence improve detection of potentially fraudulent voice interactions across Arabic, English and French. The project compares unimodal and multimodal models and investigates generalization and synthetic-data bias. [Research blueprint](../RESEARCH_BLUEPRINT.md) · [Project overview](PROJECT_OVERVIEW.md)

| Question | Scope |
|---|---|
| RQ1 | Measure complementary acoustic, prosodic and lexical value using matched text, audio and fusion models on the same frozen call IDs. Split v2 supports this comparison. |
| RQ2 | Assess cross-language and cross-speaker or speech-domain generalization. Design a separate leave-one-language-out protocol. The mixed-language Split v2 does not establish unseen language or speaker performance. |
| RQ3 | Measure reliance on synthetic TTS or vocoder fingerprints through perturbation testing and transfer to the separate ASLC-448 corpus. Reconcile its text/audio coverage and label mapping before evaluation. |

Use the active worktree at `C:/Users/user/Desktop/VishGuard` on `feature/multimodal-fusion`. Phase 1 is committed at `0f8175e`. The local Phase 1.5 source and documentation changes were prepared on top of that commit. The original extraction runs recorded `10b9404` and a dirty working tree, which remains their historical Git provenance.

The root holds `params.yaml`, the uv environment files, and the Dataset/Split DVC definitions. `data/` holds local DVC-managed raw data, `notebooks/` holds text EDA, `src/data/` holds manifest and call loaders, `src/features/` holds extraction and cache utilities, and `src/tracking/` holds MLflow integration. `configs/` holds the historical split and opt-in feature pipeline. `artifacts/` holds local manifests and feature caches, `mlruns-local/` holds SQLite and aggregate reports, and `tests/` holds unittest coverage. The proposed modeling and training modules are future work.

Follow [AGENTS.md](../AGENTS.md): read the overview, architecture, decisions and roadmap before substantial changes. Inspect implementation, reuse existing modules, use Graphify when an appropriate index is available and verify against local code, and apply Ponytail when relevant to coding. Preserve approved behavior and unrelated edits. Keep work modular, testable and reproducible, prevent evaluation leakage, and record parameters and metrics. Update roadmap and decision records after major work, architecture when structure changes, and experiment records when measured results exist.

## Frozen foundations

- Dataset v1 has 3,059 call IDs and aligned reference transcripts and audio. It is tracked by `data.dvc`. The authoritative annotation source is `data/vishguard/annotations_with_audio.json` with SHA-256 `122df959a76ec4161599c8c590468c33298ab1e63a8b21733799cb4706047d49`. Columns are `id`, `script`, `type`, `language` and top-level `audio_path`. The binary mapping is legitimate = 0 and fraudulent = 1. Exclude call IDs, paths and label-derived metadata from predictors.
- Frozen Split v2 has 2,139 train, 460 validation and 460 test calls. The seed is 42 and connected components use normalized transcript character n-gram cosine similarity at 0.85. Historical Split v1 uses 0.90 with separate configuration and artifacts. The root `dvc.yaml` and `dvc.lock` contain both split pipelines. All ten frozen artifact SHA-256 values matched the established baseline in this handoff.
- The local lock uses uv and Python 3.13.12, with the optional `multimodal` group using PyTorch 2.10.0+cu128, CUDA runtime 12.8, Transformers 4.57.6 and MLflow 3.18.1. On Windows 11 x64, the RTX 4060 Laptop GPU (8,188 MiB VRAM, driver 616.64) passed synthetic CUDA allocation, matrix multiplication and synchronization. The machine has an Intel i5-12500H and approximately 32 GB RAM. [Environment](ENVIRONMENT.md) · [Split protocol](DATA_SPLITS.md)

## Phase 1 representation and storage

| Modality | Frozen checkpoint | Revision | Width |
|---|---|---|---:|
| Text | `FacebookAI/xlm-roberta-base` (MIT) | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | 768 |
| Audio | `facebook/wav2vec2-xls-r-300m` (Apache 2.0) | `1a640f32ac3e39899438a2931f9924c02f080a54` | 1,024 |

Both use last hidden states, eval/inference mode and float32 on CUDA. Text preserves the reference transcript, uses native tokenization and 512 total tokens per window including special tokens, overlaps 64 content tokens, drops padding and special positions, and averages representations at matching token positions. The text batch limit is four windows. Audio decodes WAV with SoundFile, averages channels, resamples to 16 kHz with polyphase resampling, applies the checkpoint processor and uses 20-second windows with two seconds of overlap. It aligns chunk offsets to the convolution stride lattice and averages matching latent frames. The audio batch is one chunk. Both keep sequences of up to 128 positions and use ordered contiguous mean pooling to cap longer sequences at 128.

Production is under `artifacts/features/v1/{text,audio}/{train,val}`. Smoke is under `artifacts/feature-smoke/v1`. Partial shards under `artifacts/feature-staging` are separate from DVC outputs and may be reused on resume. Each numbered shard uses a non-executable `.safetensors` tensor map keyed by call ID plus a JSON record containing source hashes, identity, feature shapes, original and compressed lengths, chunk counts and pooling boundaries. The partition's `index.json` lists its fingerprint, shard checksums and call count. The cache validator checks identity, current source content and frozen membership, checksums, tensor dimensions, finite float32 values and sequence metadata. Completed shard records and final publication use atomic replacement. Identity covers encoder revisions, extraction semantics and selected software and source hashes. Tracking and disk-policy changes do not enter the representation identity.

## Production evidence

All four roots exist with completion indexes and entries in `configs/features/dvc.lock`. Their corresponding MLflow runs in `VishGuard/FeatureExtraction` are FINISHED, with 100% completion and validation passed. Each had zero reused shards. Full shard validation against the recorded representation origin and current frozen inputs passed for all four caches during this handoff.

| Stage suffix | Calls / chunks / shards | Total / inference seconds | Inference chunks/s | Peak allocated / reserved bytes | Cache bytes | MLflow run ID |
|---|---|---:|---:|---|---:|---|
| text-train | 2,139 / 2,139 / 67 | 68.199 / 27.783 | 76.990 | 1,127,217,152 / 1,174,405,120 | 501,808,592 | `f0450c157d7a49d29f8b179f45d908a4` |
| text-val | 460 / 460 / 15 | 54.412 / 7.497 | 61.361 | 1,127,151,616 / 1,174,405,120 | 108,993,706 | `31dd4d91784d418cbcd8ab84582268ff` |
| audio-train | 2,139 / 3,295 / 67 | 704.103 / 547.555 | 6.018 | 1,736,591,872 / 1,828,716,544 | 1,124,942,891 | `9cb7ab64bf384ce0adf5cfd53b65a3a0` |
| audio-val | 460 / 706 / 15 | 175.615 / 117.689 | 5.999 | 1,736,591,872 / 1,828,716,544 | 241,924,664 | `1653874dbfb14a9597db568e9ccc8909` |

Matching cache fingerprints respectively:

- Text train `4fe2e00a60656389ca9e2e70efcfabe5e7daa10fd1e31ebf50702d24e48b21a1`
- Text val `8fc74d2e7afda12ef6e542146fdd00687b2a30c732553aebb806f1b3915629e6`
- Audio train `d13e3aa63225f1a590266f8e37c6fe36c5f891e26889816d462bf558dca7a8b1`
- Audio val `63c9ba635f46336240d0fc68a45dabb6175049debafa0ab6ca9f2faffef1a0d6`

MLflow uses SQLite at `mlruns-local/mlflow.db` and local aggregate artifacts. Runs record Git state, hashes, checkpoint revisions, phase timings, resource use, counts, throughput and validation. Inference throughput uses synchronized forwards and new chunks. Smoke runs `fcd76abe82a94688bb0ff27164b02aeb` (text) and `e8de37b9e39f4f6c8ddf378d3dfbfa42` (audio) are separate two-call runs. No model training or evaluation metrics exist in this Phase 1 evidence. [Tracking guide](EXPERIMENT_TRACKING.md)

### Phase 1.5 provenance verification

Ruff formatting changed the committed bytes of the two source files used by the cache fingerprint. The extraction-time Git blobs were recovered and restored exactly. All four production partitions and both isolated smoke caches passed the existing strict CLI validator. Text and audio call IDs matched the frozen train and validation manifests exactly. Before-and-after SHA-256 checks covered every production cache file and all ten split artifacts. The production indexes, safetensors, shard records, and original MLflow evidence retain their historical provenance.

The root DVC dataset and split stages are current after exact restoration of the splitter. The opt-in extraction stages still report seven source dependencies as modified. Their feature lock remains the historical extraction record. This drift concerns extraction reproduction and lock maintenance. Strict cache validation is the gate for Phase 2 consumption. See [DECISIONS.md](DECISIONS.md) for the source hashes, prevention policy, and deferred DVC operation.

### Commands from the repository root

Environment, status and cache validation commands:

```powershell
uv lock --check
uv run --no-sync python -m src.features.cli config-check
uv run --no-sync dvc status
uv run --no-sync python -m src.features.cli validate --modality text --partition train
uv run --no-sync python -m src.features.cli validate --modality audio --partition train
uv run --no-sync python -m src.features.cli validate --modality text --partition val
uv run --no-sync python -m src.features.cli validate --modality audio --partition val
```

The unittest suite covers versions, grouping and manifests, extraction authorization, sequence processing, mock encoders, cache validation, restart, disk and timing checks, isolated SQLite tracking, and notebook contracts. Refresh tests and lint with:

```powershell
uv run --no-sync python -m unittest discover -s tests -q
uv run --no-sync ruff check src tests
```

The production reproduction or resume commands below are retained for a separately authorized extraction operation. Review the feature DVC dependency drift before using them. DVC versions successful output locally and writes `configs/features/dvc.lock`. Repeat only the interrupted target when resuming. See [ENVIRONMENT.md](ENVIRONMENT.md) and [EXPERIMENT_TRACKING.md](EXPERIMENT_TRACKING.md).

```powershell
$env:VISHGUARD_FEATURE_EXECUTE = '1'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@text-train'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@audio-train'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@text-val'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@audio-val'
Remove-Item Env:VISHGUARD_FEATURE_EXECUTE
```

## Approved Phase 2 design (planned)

- Build a shared cached-feature dataset that joins frozen split membership, text, audio and binary labels by call ID. Dynamically pad each modality and return boolean validity masks. Use masks consistently in pooling, attention and any sequence reduction. Check mask polarity at the PyTorch attention interface and keep padded positions out of the reduction.
- Project text from 768 to 128 and audio from 1,024 to 128 with the shared design **Linear → LayerNorm → GELU**, using separate modality parameters.
- Implement five variants through one configuration-driven model factory: concatenation fusion, vector-valued gated fusion, one bidirectional cross-attention block, text-only control, and audio-only control. Cross attention uses four heads, feed-forward dimension 256 and sinusoidal positional encoding. The two controls use only their designated modality. Preserve comparable training interfaces across variants.
- Use the common MLP classifier design with hidden widths `[128, 64]`, dropout 0.3 and one raw binary logit per call. Exact pooling and shape contracts should be explicit in the implementation and its tests.

## Future experiments and remaining work

After Phase 2, implement a shared training and evaluation pipeline in Phase 3. Run pilots before the controlled matrix of five models by five seeds (42, 123, 2024, 2025, 2026), for 25 controlled runs. Version experiments with DVC and track them in MLflow. Use only training and validation during development, and validation only for choosing models and settings. Reserve test feature extraction and final evaluation for a separate explicitly authorized pass. Produce a comparative research report with variation across seeds and per-language behavior where appropriate.

Test feature directories for text and audio were absent at inspection. AWS S3 synchronization remains deferred. Preserve Dataset v1, both frozen split versions and existing feature artifacts. Synthetic speech, reference transcripts and unknown speaker, campaign, template and recording ancestry limit real-call claims. Cross-platform bitwise identity has not been established. RQ2 and RQ3 require separate protocols and evidence rather than extrapolation from RQ1.

## Source of truth for the next conversation

- Start with [AGENTS.md](../AGENTS.md), [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md), [ARCHITECTURE.md](ARCHITECTURE.md), [DECISIONS.md](DECISIONS.md), [ROADMAP.md](ROADMAP.md), and the [research blueprint](../RESEARCH_BLUEPRINT.md).
- Read [DATA_SPLITS.md](DATA_SPLITS.md), the [multimodal runbook](MULTIMODAL_ARCHITECTURE.md), [ENVIRONMENT.md](ENVIRONMENT.md), [EXPERIMENT_TRACKING.md](EXPERIMENT_TRACKING.md), and [EXPERIMENTS.md](EXPERIMENTS.md).
- Inspect [params.yaml](../params.yaml), [split pipeline](../dvc.yaml), [split lock](../dvc.lock), [v1 configuration](../configs/splits/v1.yaml), [feature pipeline](../configs/features/dvc.yaml), [feature lock](../configs/features/dvc.lock), [pyproject.toml](../pyproject.toml), and [uv.lock](../uv.lock).
- Read [call loader](../src/data/multimodal.py), [split loader](../src/data/splits.py), [cache reader](../src/features/cache.py), [identity and validation](../src/features/extract.py), [encoder adapters](../src/features/encoders.py), [sequence operations](../src/features/sequences.py), [CLI](../src/features/cli.py), [MLflow lifecycle](../src/tracking/local.py), and the [feature](../tests/test_feature_pipeline.py) and [split](../tests/test_splits.py) tests. Confirm the local completion indexes and matching MLflow runs before relying on any generated artifact.
