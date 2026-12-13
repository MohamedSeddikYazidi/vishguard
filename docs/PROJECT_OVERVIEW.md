
# VISHGUARD — Project Overview

## 1. Project Identity

**Name:** VISHGUARD
**Domain:** Cybersecurity, Artificial Intelligence, NLP,
Audio Processing and Multimodal Learning

**Project type:** AI/ML research and engineering

**Status:** Research and development.
Implementation status must be verified from source code.

## 2. Problem Statement

Voice phishing (vishing) is a social engineering attack
in which an attacker uses voice communication to
manipulate victims into revealing sensitive information
or performing fraudulent actions.

Traditional security mechanisms may struggle to detect
the semantic and acoustic indicators of these attacks.

VISHGUARD investigates AI-based approaches to identify
potential vishing attempts using speech transcripts,
audio signals and multimodal information.

## 3. Main Objective

Develop and evaluate an AI-powered system capable of
classifying voice interactions as potentially fraudulent
or legitimate.

The system should investigate whether combining
textual and acoustic information improves detection
compared with unimodal approaches.

## 4. Research Objectives

1. Study existing approaches for vishing detection.
2. Explore and validate available datasets.
3. Build text-based detection models.
4. Build audio-based detection models.
5. Investigate multimodal fusion techniques.
6. Compare model performance and robustness.
7. Study model interpretability.
8. Explore practical inference and deployment options.

These are objectives, not completed features.

## 5. Proposed Modeling Approaches

### Text modality
- Extract transcripts from audio when needed.
- Clean and normalize textual data.
- Develop classical ML baselines.
- Experiment with transformer-based models.

### Audio modality
- Preprocess audio recordings.
- Extract acoustic representations.
- Evaluate classical and deep learning models.

### Multimodal learning
- Combine text and audio representations.
- Investigate early fusion and late fusion.
- Consider cross-attention architectures.
- Compare unimodal and multimodal performance.

## 6. Dataset

Candidate dataset:
Zenodo record 20429763.

Dataset structure, licensing, labels, modalities,
and train/test partitions must be verified before use.

Additional datasets may be considered.

## 7. Methodology

Use CRISP-DM as the project methodology:

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment

## 8. Evaluation Strategy

Potential evaluation metrics:
- Precision
- Recall
- F1-score
- ROC-AUC and PR-AUC, where appropriate
- Confusion matrix
- False positive and false negative analysis

Evaluation must account for class imbalance,
data leakage and distribution shifts.

## 9. Expected Deliverables

- Reproducible data preparation pipeline
- Trained and evaluated detection models
- Comparison of unimodal and multimodal methods
- Experiment tracking and documentation
- Optional prototype inference application
- Research report and technical documentation

## 10. Project Constraints

- Avoid training/test data leakage.
- Ensure reproducibility.
- Document all experiments.
- Do not fabricate model results.
- Consider privacy and responsible data handling.
- Do not assume research models are production-ready.

## 11. Current Project State

The research direction and objectives are defined.

The actual implementation state, available datasets,
trained models and technology stack must be confirmed
against the repository and experiment records.
