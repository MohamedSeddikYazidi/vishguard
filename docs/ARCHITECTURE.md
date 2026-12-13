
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

`pyproject.toml` declares the current split runtime and DVC S3 dependencies, with `dev` and `eda` groups for Ruff and existing notebooks. `.python-version` pins Python 3.13.12 and `uv.lock` resolves transitive packages. uv creates the ignored `.venv`; `venv/` is a separate pre-existing environment. Future model and GPU dependencies are undecided and must be added only with an implementation. See `docs/ENVIRONMENT.md`.

## Phase 1 multimodal extraction
The call loader, frozen encoder adapters, cache and tracking modules support guarded Phase 1 extraction. The default DVC pipeline covers the splits. Explicit production targets live under `configs/features`, with separate staging and finished feature paths. See [MULTIMODAL_ARCHITECTURE.md](MULTIMODAL_ARCHITECTURE.md) for the manual workflow and verification limits.
