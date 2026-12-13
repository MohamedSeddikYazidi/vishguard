# Multimodal feature extraction and cache verification

Phase 1 completed guarded extraction, publication of the four train and validation caches, and local MLflow tracking. Phase 1.5 restored the exact source bytes recorded by those caches and verified them with the strict validator. Dataset and hardware measurements below describe the original local inspection. See [HANDOFF.md](HANDOFF.md) for run IDs and production measurements.

## Verified local hardware

Windows 11 Professional x64; Intel i5-12500H (16 logical cores); 33,268,216 KiB visible RAM and 16,645,748 KiB available at inspection. NVIDIA RTX 4060 Laptop GPU, 8,188 MiB VRAM, 7,956 MiB free at inspection, driver 616.64. NVIDIA-SMI advertises CUDA driver compatibility 13.4. This is not a CUDA Toolkit or installed PyTorch runtime measurement. C: had 40,173,101,056 bytes free before dependency downloads.

## Verified source metadata

The initial metadata-only inspection resolved `FacebookAI/xlm-roberta-base` to `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` (MIT) and `facebook/wav2vec2-xls-r-300m` to `1a640f32ac3e39899438a2931f9924c02f080a54` (Apache 2.0). The subsequent smoke and production runs used these same revisions.

## Dataset inspection

All 3,059 calls passed manifest checksums, strict ID membership, unique contained audio-path checks, filename identity, and transcript-file correspondence. Training duration min/median/p95/max is 9.999875/20.931/31.792993/37.091995 seconds. Whitespace word counts are 24/48/74/89 at the same percentiles. Rates are 24 kHz (1,102), 44.1 kHz (796), and 48 kHz (241). Audio is stereo for 1,774 calls and mono for 365. Expected 20-second windows with 2-second overlap yield 3,295 training chunks. All 2,139 training WAV files decoded, with zero empty or nonfinite recordings. Checkpoint tokenizer statistics are pending.

Maximum float32 feature payload across 3,059 calls is 2,806,644,736 bytes (128 positions, 768+1,024 dimensions). Allow for a DVC copy, temporary shards, metadata, and checkpoint downloads in the staging budget. The measured production peaks were approximately 1.13 GB allocated for text and 1.74 GB for audio. See [HANDOFF.md](HANDOFF.md#production-evidence) for exact measurements and batch settings.

## Implemented components

Phase 3 extends cache consumption with an explicit modality selection. The training CLI accepts only train and validation development data. The text-only and audio-only controls open only the selected modality's shards. Cache identity remains governed by the Phase 1 extraction contract. Run planning can strictly verify current caches without executing a model forward on production calls. [Training runbook](TRAINING_RUNBOOK.md)

The call loader reuses split utilities and joins strictly by call ID. The feature modules validate settings, process windows, calculate convolution frame counts, compress sequences, store safetensors and verify cache integrity. The tracking module manages the local MLflow run lifecycle. The CLI supports configuration checks, dry runs, synthetic CUDA diagnostics, authorized extraction and cache validation.

## Verification on 2026-12-13

Python 3.13.12, PyTorch 2.10.0+cu128, CUDA runtime 12.8, Transformers 4.57.6, and MLflow 3.18.1 were verified locally. Synthetic CUDA allocation, matrix multiplication, and synchronization passed. The four production stages completed and have local DVC lock entries. All four production partitions and both smoke caches passed the strict CLI validator again after Phase 1.5 source restoration. All ten frozen split SHA-256 values matched the baseline.

Root dataset and split DVC status is current. The separate feature pipeline retains extraction-time metadata and reports seven source dependencies as modified. The cache validator checks current representation provenance and payloads independently of feature stage freshness. See [DECISIONS.md](DECISIONS.md#phase-15-source-provenance-reconciliation-2026-12-13) for the remediation boundary and supported follow-up operation.

Historical extraction workflow from PowerShell at the repository root. For cache consumption, use the `validate` commands. Any smoke or production extraction requires separate authorization and review of DVC dependency state.

```powershell
uv run --no-sync python -m src.features.cli cuda-check
uv run --no-sync python -m src.features.cli config-check
uv run --no-sync python -m src.features.cli plan --modality audio --partition train
uv run --no-sync python -m src.features.cli extract --modality text --smoke --authorize-smoke
uv run --no-sync python -m src.features.cli extract --modality audio --smoke --authorize-smoke
uv run --no-sync python -m src.features.cli validate --modality text --smoke
uv run --no-sync python -m src.features.cli validate --modality audio --smoke

# After reviewing both smoke runs, explicitly authorize one production target.
$env:VISHGUARD_FEATURE_EXECUTE = '1'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@text-train'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@audio-train'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@text-val'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@audio-val'
Remove-Item Env:VISHGUARD_FEATURE_EXECUTE
uv run --no-sync python -m src.features.cli validate --modality text --partition train
uv run --no-sync python -m src.features.cli validate --modality audio --partition train
uv run --no-sync python -m src.features.cli validate --modality text --partition val
uv run --no-sync python -m src.features.cli validate --modality audio --partition val
```

Smoke commands may download the pinned checkpoints and extract only two training calls to `artifacts/feature-smoke/v1`. Review shapes, length statistics, and peak VRAM before production. XLS-R uses the PyTorch-format weights published at its pinned revision. Train and validation use the four explicitly targeted DVC stages under `configs/features`. For validation extraction use the `text-val` or `audio-val` target. Test extraction is excluded from these stages and requires a separate manual CLI request with both `--execute` and `--authorize-test`.

Resume by setting the authorization variable and repeating the interrupted target. For example, for training audio:

```powershell
$env:VISHGUARD_FEATURE_EXECUTE = '1'
uv run --no-sync dvc repro 'configs/features/dvc.yaml:extract@audio-train'
Remove-Item Env:VISHGUARD_FEATURE_EXECUTE
uv run --no-sync dvc status 'configs/features/dvc.yaml:extract@audio-train'
```

Each shard stores call IDs, source hashes, encoder identity, sequence metadata, and a checksum. An interrupted run reuses verified shards from `artifacts/feature-staging` and stops on stale or corrupt committed shards. Successful DVC reproduction versions the completed output in the local DVC cache and writes `configs/features/dvc.lock`. This also works if a completed, valid cache was produced by the CLI before DVC reproduction. Use the same target in `dvc status` to inspect its versioning state.

The disk check uses the expected maximum tensor payload, metadata, one temporary shard, one DVC copy on its configured volume, and the reserve and percentage margin in `multimodal.disk_preflight`. It budgets the full partition on resume and reports available bytes per volume. Check the plan before each stage. Keep the verified model weights available locally, since the feature-space estimate does not include model downloads.

Feature identity covers the settings and packages that affect representations, pinned encoder and sequence code, and frozen inputs. It excludes disk policy, tracking packages, and timing orchestration. The two pre-audit smoke caches remain readable with their original metadata and checksums through an explicit source-revision compatibility check. Changes to encoder or sequence code outside that equivalence still invalidate the applicable cache.

## Historical smoke audit

Both real smoke runs reached 100%, passed cache validation, and ended FINISHED in MLflow. They processed the same two Arabic training calls. Text tensors were `[86, 768]` and `[89, 768]`, each from a single window without compression. Audio tensors were both `[128, 1024]`, compressed from 1,505 and 1,576 frames. Both recordings were stereo, sampled at 44.1 and 48 kHz, and each crossed the 20-second chunk boundary. All values were finite float32. The audited encoder revisions match the pinned configuration.

The real smoke sample did not exercise English or French, mono or 24 kHz input, single-chunk audio, or text compression, overlapping text windows and maximum-size text batches. The mocked suite covers text overlap and audio boundaries. The measured peaks are for the two audited calls and do not establish worst-case VRAM or production throughput.

The initial settings are four text windows per forward pass and one audio chunk per forward pass, with float32 computation and storage, CUDA required, and at most 128 compressed positions. The text adapter averages overlapping representations at the same token position. The audio adapter averages at matching convolution-frame lattice positions after mono downmix and 16 kHz resampling. Machine-to-machine bitwise identity has not been established.

The eventual variants are concatenation MLP, gated fusion, bidirectional cross attention, text control, and audio control. The five seeds are 42, 123, 2024, 2025, and 2026. Phase 2 retains projection width 128, four attention heads and one bidirectional block. Synthetic speech, reference transcripts and unknown speaker, campaign, template and recording ancestry remain scientific limitations.
