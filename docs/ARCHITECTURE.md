
# VISHGUARD — System Architecture

## 1. Architecture Status

This document describes the proposed architecture.

It must not be interpreted as an implemented system
unless verified against the current repository.

Architecture decisions should be documented in
docs/DECISIONS.md.

## 2. Architecture Overview

VISHGUARD investigates three detection pipelines:

1. Text-based detection
2. Audio-based detection
3. Multimodal detection

These pipelines should support independent training,
evaluation, and comparison.

## 3. Data Layer

Responsibilities:
- Load datasets and metadata.
- Validate data quality and labels.
- Handle audio and transcript availability.
- Create reproducible train/validation/test splits.
- Prevent speaker and recording leakage.

Potential directories:
- data/raw/
- data/interim/
- data/processed/

Large datasets should not be committed to Git.

## 4. Text Processing Pipeline

Proposed stages:

Audio input
    ↓
Speech-to-text (when transcripts are unavailable)
    ↓
Text normalization
    ↓
Tokenization / Feature extraction
    ↓
Text classification model
    ↓
Prediction scores

Candidate approaches:
- TF-IDF + Logistic Regression
- Transformer-based classification

Final model selection depends on experiments.

## 5. Audio Processing Pipeline

Proposed stages:

Audio input
    ↓
Resampling / Audio validation
    ↓
Feature extraction
    ↓
Audio classification model
    ↓
Prediction scores

Candidate features:
- MFCCs
- Spectrograms
- Learned audio embeddings

Candidate models:
- Classical ML baselines
- CNN-based classifiers
- Pretrained audio encoders

## 6. Multimodal Pipeline

Combine information from both modalities.

Candidate strategies:

### Early fusion
Concatenate or align modality representations
before the prediction layer.

### Late fusion
Combine predictions from independently trained
text and audio classifiers.

### Cross-attention
Explore learned interactions between textual
and acoustic representations.

These methods must be experimentally compared.

## 7. Model Evaluation

Each model should use:
- Documented data splits
- Reproducible preprocessing
- Shared evaluation protocols
- Appropriate classification metrics
- Error analysis

Compare text-only, audio-only and multimodal
models using the same held-out test examples
where the dataset permits.

## 8. Proposed Code Organization

src/
├── data/
├── preprocessing/
│   ├── text/
│   └── audio/
├── features/
├── models/
│   ├── text/
│   ├── audio/
│   └── multimodal/
├── training/
├── evaluation/
└── inference/

This is a proposed structure.
Inspect the existing repository before modifying it.
Do not reorganize existing working code automatically.

## 9. Inference Layer

Potential future responsibilities:
- Accept supported audio input
- Perform required preprocessing
- Execute the selected model
- Return predicted class and confidence
- Handle errors and invalid inputs

Framework and deployment details are undecided.

## 10. Technology Decisions

Confirmed:
- Python-oriented ML engineering direction
- Text, audio and multimodal research scope

To be selected:
- ML and deep learning libraries
- Audio preprocessing libraries
- Model tracking solution
- Inference framework
- Deployment infrastructure

Technology choices must be justified and
recorded before being treated as established.

## 11. Engineering Principles

- Modular components
- Reusable preprocessing and evaluation
- Reproducible experiments
- Clear separation of concerns
- Minimal duplication
- Automated testing where feasible
- Explicit configuration management

## 12. Architecture Evolution

When making significant architectural changes:
1. Inspect existing code.
2. Analyze dependencies using Graphify if available.
3. Identify reusable components using Ponytail.
4. Explain the proposed change.
5. Implement and test.
6. Update this document.
7. Record important decisions in DECISIONS.md.

## 13. Implemented data splitting

`src/data/splits.py` implements the VISHGUARD call-level, similarity-grouped split and validation CLI. The root `params.yaml` configures current Split v2; `configs/splits/v1.yaml` preserves the historical Split v1 settings. `dvc.yaml` runs independent generation and validation stages for both. Frozen ID manifests live under `artifacts/splits/v1/` and `artifacts/splits/v2/` as separate DVC stage outputs, outside the existing `data.dvc` raw-data output. See `docs/DATA_SPLITS.md` for the protocols and limits.

## 14. Implemented Python environment

`pyproject.toml` declares the split runtime and DVC S3 dependencies. The `dev` and `eda` groups supply Ruff and notebook tooling. The `multimodal` group supplies the existing PyTorch CUDA 12.8 environment, encoder tooling, and MLflow. `.python-version` pins Python 3.13.12 and `uv.lock` resolves transitive packages. See [ENVIRONMENT.md](ENVIRONMENT.md).

## Phase 1 multimodal extraction
The call loader, frozen encoder adapters, cache and tracking modules support guarded Phase 1 extraction. The default DVC pipeline covers the splits. Explicit production targets live under `configs/features`, with separate staging and finished feature paths. See [MULTIMODAL_ARCHITECTURE.md](MULTIMODAL_ARCHITECTURE.md) for the manual workflow and verification limits.

## Phase 3 shared training and validation

`src/training/cli.py` resolves the model, training, evaluation and experiment settings. `runner.py` verifies authorization, validates train and validation cache identities through `CachedFeatureDataset`, and builds the selected factory model and loaders. It uses `engine.py` for training and frozen-order validation, `metrics.py` for partition and language metrics, `checkpoint.py` for atomic epoch-boundary resume and best-weight selection, and `reporting.py` for aggregate plots and paired-seed comparison. `provenance.py` and `reproducibility.py` capture the protocol, hardware, environment and RNG state. The runner delegates the local MLflow lifecycle to `src/tracking/local.py`. Completed output is published under a per-run directory for opt-in DVC versioning. [Runbook](TRAINING_RUNBOOK.md)

### Phase 4C diagnostic execution

`src/training/negative_controls.py` uses the shared model factory, cached dataset, optimizer-step engine, evaluation metrics and private prediction writer. The fixed control isolates the training loader from validation, records permutation checks at each batch, and evaluates the predeclared checkpoints after training. The zero-update control uses the same validation path with independently seeded initial weights. [Diagnostic protocol](DIAGNOSTICS.md#phase-4c-fixed-protocol-negative-controls)

## Phase 2 cached-feature classifiers

`src/data/cached_features.py` exposes `CachedFeatureDataset` and `collate_features`. A dataset joins frozen train or validation membership to annotation labels by call ID and validates both production cache indexes with the Phase 1 `validate_cache` contract. Opening the dataset hashes text from the checked annotation and streams the selected WAV bytes for provenance. Sample access reads a tensor by call ID from each validated safetensors shard. The cache must remain immutable for the life of the dataset. Transcript sidecars and audio decoding are outside this path.

The collator pads text and audio independently and returns `[B, Lt, 768]` and `[B, La, 1024]` inputs with boolean validity masks of shape `[B, Lt]` and `[B, La]`. `True` marks a valid position. Labels are float32 `[B]`. Call IDs and languages travel outside the model inputs.

The factory accepts `concat`, `gated`, `cross_attention`, `text_only`, and `audio_only`. Each active modality uses its own `Linear → LayerNorm → GELU` projection. Concatenation and gating use masked means, and the gate uses a sigmoid per projected channel. Cross-attention adds sinusoidal positions and updates each stream from the other stream in parallel using four heads, residual connections, LayerNorm and a width-256 feed-forward sublayer. The context validity mask is inverted for PyTorch key padding. Padded query positions are cleared before masked means, and the two means are concatenated. Unimodal controls instantiate and consume only their own projection. The shared `[128, 64]` head applies GELU and dropout `0.3` and returns raw logits of shape `[B]`.

```python
import yaml
from torch.utils.data import DataLoader

from src.data.cached_features import CachedFeatureDataset, collate_features
from src.data.splits import ROOT
from src.models.multimodal import build_model

config = yaml.safe_load((ROOT / "params.yaml").read_bytes())["model"]
dataset = CachedFeatureDataset("val")
loader = DataLoader(dataset, batch_size=4, collate_fn=collate_features)
batch = next(iter(loader))
model = build_model({**config, "variant": "cross_attention"})
logits = model(**batch["inputs"])
```

The model configuration is separate from `split` and `multimodal` and does not enter extraction fingerprints. The shared training and evaluation pipeline remains Phase 3 work. [Experiment protocol](EXPERIMENTS.md)
