# Research Blueprint & Engineering Roadmap: Détection du Vishing (Voice Phishing)

**Project:** Détection du Vishing using the VISHGUARD Dataset  
**Role:** AI Research Assistant & MLOps Engineer  
**Date:** November 2026  
**Status:** Implementation Phase Kick-off  

---

## Executive Summary

This document establishes the theoretical foundation, empirical dataset analysis, deep learning architecture, bias mitigation strategies, engineering execution roadmap, and collaborative 4-person team workflow for detecting **Voice Phishing (Vishing)**. 

Using the multilingual **VISHGUARD** dataset (English, French, and Modern Standard Arabic) along with the conversational **ASLC-448** Arabic scam benchmark, this project investigates multimodal detection combining linguistic features, acoustic foundation embeddings, and prosodic markers, while resolving the critical challenge of **validity bias** in synthetic Text-to-Speech (TTS) datasets.

---

## 1. Workspace & Dataset Inspection Findings

An empirical scan and exploratory data analysis was conducted directly across the local repository (`data/vishguard/` and `data/arabic_scam/`).

### 1.1 Dataset Inventory & Storage Architecture

* **Primary Corpus (`data/vishguard/`)**:
  * **Master Annotations:** `annotations_with_audio.json` containing **3,059** annotated records.
  * **Audio Corpus:** 3,059 `.wav` files located in `audio/` (100% matched, 0 missing files).
  * **Transcripts:** 3,059 aligned `.txt` files in `transcripts/`.
  * **Version Control:** Managed via Data Version Control (`data.dvc`) pointing to remote cloud storage.
* **Secondary In-the-Wild Benchmark (`data/arabic_scam/` - ASLC-448)**:
  * 422 conversational audio recordings (233 scam, 189 legitimate) across 8 Arabic dialects (Egyptian, Jordanian, Gulf, MSA, Sudanese, Saudi, Iraqi, Syrian).
  * Turn-by-turn dialogue transcripts with continuous severity scores (urgency, threat, financial pressure, impersonation, sensitive info requests).

```
VishGuard/
├── data/
│   ├── vishguard/                         # 3,059 multilingual synthetic samples
│   │   ├── audio/                         # WAV recordings (10s – 38s)
│   │   ├── transcripts/                   # Aligned text scripts
│   │   ├── annotations_with_audio.json    # Authoritative annotations & labels
│   │   ├── vishguard_data.json            # Pre-noise mixing legacy metadata
│   │   └── documentation/                 # Licensing, schemas, baseline protocols
│   └── arabic_scam/                       # ASLC-448 conversational validation set
│       ├── audio_metadata.csv             # Index of WAV calls & dialect labels
│       └── dataset_with_audio.xlsx        # Dialogue turns + audio links
├── .dvc/ & data.dvc                       # DVC remote tracking
├── README.md                              # Repository overview
└── RESEARCH_BLUEPRINT.md                  # This architecture specification
```

---

### 1.2 Data Distributions & Statistical Properties

#### Class Balance Across Languages
The VISHGUARD corpus exhibits near-perfect class balance across all three supported languages:

| Language | Fraudulent Calls | Legitimate Calls | Total Samples | % of Dataset |
|:---|:---:|:---:|:---:|:---:|
| **English (`en`)** | 529 (49.67%) | 536 (50.33%) | 1,065 | 34.82% |
| **Arabic (`ar` - MSA)** | 499 (50.00%) | 499 (50.00%) | 998 | 32.63% |
| **French (`fr`)** | 502 (50.40%) | 494 (49.60%) | 996 | 32.56% |
| **TOTAL** | **1,530 (50.02%)** | **1,529 (49.98%)** | **3,059** | **100.0%** |

#### Audio & Lexical Profiles
* **Audio Characteristics**:
  * Sampling rates vary across files (`24,000 Hz`, `44,100 Hz`, and `48,000 Hz`) with a mix of stereo and mono audio.  
    > **Data Engineering Requirement:** Audio must be systematically resampled to **16 kHz mono 16-bit PCM** during ingestion.
  * Audio duration: $\mu = 21.74\,\text{s}$, $\sigma = 5.97\,\text{s}$, range $[10.00\,\text{s}, 38.05\,\text{s}]$, median $= 20.93\,\text{s}$.
* **Lexical Properties**:
  * Word count per call: $\mu = 81.16$, $\sigma = 32.77$, range $[25, 160]$, median $= 65.00$.

#### Annotation Breakdown & Structural Insights

1. **Persuasion Patterns (Exclusive to Fraudulent Calls)**:
   Persuasion strategies are annotated strictly as social-engineering attack vectors on fraudulent calls ($0$ occurrences in legitimate calls):
   * `urgency`: 1,497 occurrences (97.8% of fraudulent calls)
   * `scarcity`: 1,427 occurrences (93.3% of fraudulent calls)
   * `threat`: 1,136 occurrences (74.2% of fraudulent calls)
   * `authority`: 1,034 occurrences (67.6% of fraudulent calls)
   * `reward`: 659 occurrences (43.1% of fraudulent calls)

2. **Perceived Emotional Tone**:
   * *Fraudulent Calls:* Characterized by `authority` (1,036), `fear` (784), `urgency` (566), `excitement` (385), and `anxiety` (284).
   * *Legitimate Calls:* Dominated by `neutral` (883), `friendly` (494), `calm` (370), and `reassuring` (255).

3. **Behavioral & Interaction Markers**:
   * *Fraudulent Calls:* Marked by deliberate conversational friction: `irregular_speech` (1,005 fraud vs. 3 legit), `long_silence` (917 fraud vs. 3 legit), and `interruptions` (520 fraud vs. 8 legit).

---

## 2. Core Research Blueprint Alignment

### 2.1 Research Questions (RQs) Formulation

* **RQ1: Value of Multimodality**  
  *Do emotional, prosodic, and acoustic signals provide complementary predictive value beyond lexical transcripts alone?*  
  * **Hypothesis:** Lexical models capture scam semantic cues (e.g., "bank fraud department", "immediate wire transfer"), but acoustic and prosodic models capture conversational urgency, synthetic stress, and speaking rate, enhancing detection early in the call and reducing false alarms.
  * **Validation Protocol:** Modality ablation matrix: Text-only vs. Audio-only vs. Early Fusion (concatenation) vs. Cross-Attention Fusion.

* **RQ2: Cross-Lingual & Cross-Speaker Generalization**  
  *Does the multimodal architecture generalize across languages (EN, FR, MSA) and unseen speech domains?*  
  * **Hypothesis:** Shared cross-lingual representations (XLM-R / XLS-R) learn language-agnostic persuasion semantics, enabling effective zero-shot and few-shot cross-lingual transfer.
  * **Validation Protocol:** Leave-One-Language-Out (LOLO) experiments (e.g., train on EN + FR, evaluate zero-shot on AR).

* **RQ3: Validity Bias & Synthetic TTS Fingerprints**  
  *To what extent do model predictions rely on synthetic TTS artifacts (vocoder phase quirks, high-frequency spectral artifacts) rather than genuine social-engineering markers?*  
  * **Hypothesis:** Deep speech encoders can easily overfit to the single neural TTS voice used per language in VISHGUARD.
  * **Validation Protocol:** Out-of-distribution evaluation against ASLC-448 (real human speech) and synthetic perturbation stress tests.

---

### 2.2 Modular Architecture Design

The proposed system adopts a **Bidirectional Cross-Attention Multimodal Network** inspired by Penaganti et al. (2026), enhanced with multi-task prediction heads that enforce meaningful inductive biases.

```mermaid
flowchart TD
    subgraph INGESTION["1. Ingestion & Preprocessing"]
        RAW_WAV["Raw WAV (10-38s, Multi-SR)"] --> RESAMPLE["16 kHz Mono Standardizer + Telephony Filter"]
        RAW_TXT["Transcripts / Scripts"] --> TXT_NORM["Text Normalizer (EN, FR, AR)"]
    end

    subgraph ENCODERS["2. Feature Extraction Encoders"]
        TXT_NORM --> ENC_T["Multilingual Text Encoder<br/>(XLM-RoBERTa / Qwen-Embedding)<br/>Tokens: T in R^{L_t x d_t}"]
        RESAMPLE --> ENC_A["Acoustic SSL Encoder<br/>(Wav2Vec 2.0 XLSR-53 / Whisper)<br/>Frames: A in R^{L_a x d_a}"]
        RESAMPLE --> ENC_P["Prosody & Emotion Extractor<br/>(eGeMAPS OpenSMILE: F0, Jitter, Shimmer)<br/>Vector: P in R^{d_p}"]
    end

    subgraph PROJECTION["3. Latent Projections"]
        ENC_T --> PROJ_T["Linear Projection: d_t -> d_h"]
        ENC_A --> PROJ_A["Linear Projection: d_a -> d_h"]
    end

    subgraph FUSION["4. Multimodal Cross-Attention Fusion (Penaganti et al., 2026)"]
        PROJ_T --> CA_TA["Text-to-Audio Cross-Attention<br/>Q_a = W_q A, K_t = W_k T, V_t = W_v T"]
        PROJ_A --> CA_AT["Audio-to-Text Cross-Attention<br/>Q_t = W_q T, K_a = W_k A, V_a = W_v A"]
        CA_TA --> GMU["Gated Multimodal Unit (GMU) & LayerNorm"]
        CA_AT --> GMU
        ENC_P --> PROS_INJ["Prosodic Feature Injection"]
        GMU --> PROS_INJ
        PROS_INJ --> JOINT_REP["Joint Multimodal Embedding (h_fused)"]
    end

    subgraph HEADS["5. Multi-Task Classification Heads"]
        JOINT_REP --> HEAD_VISH["Primary Head: Binary Vishing Detection<br/>(Scam vs. Legitimate)"]
        JOINT_REP --> HEAD_PERS["Auxiliary Head 1: Multi-label Persuasion Tactics<br/>(Urgency, Threat, Scarcity, Authority, Reward)"]
        JOINT_REP --> HEAD_EMOT["Auxiliary Head 2: Emotional Stance Classifier<br/>(Fear, Calm, Friendly, Urgent, Authoritative)"]
        JOINT_REP --> HEAD_GRL["Adversarial Head: GRL Domain Discriminator<br/>(Synthesizer & Language Invariance)"]
    end
```

#### Core Components
1. **Linguistic Encoder**: Pretrained `FacebookAI/xlm-roberta-base` mapping token sequences to contextual embeddings $T \in \mathbb{R}^{L_t \times d_t}$.
2. **Acoustic Foundation Encoder**: Self-supervised `wav2vec2-large-xlsr-53` or Whisper-Encoder extracting frame-level acoustic representations $A \in \mathbb{R}^{L_a \times d_a}$.
3. **Prosodic Feature Stream**: Fixed 88-dimensional eGeMAPS acoustic parameter set extracted via `openSMILE` (F0 pitch trajectory, formant frequencies, jitter, shimmer, harmonic-to-noise ratio).
4. **Cross-Attention Fusion (Penaganti et al., 2026)**:
   * Symmetric query-key-value cross-attention:
     $$\text{Attn}_{T \to A} = \text{Softmax}\left(\frac{Q_A K_T^T}{\sqrt{d_h}}\right) V_T, \quad \text{Attn}_{A \to T} = \text{Softmax}\left(\frac{Q_T K_A^T}{\sqrt{d_h}}\right) V_A$$
   * **Gated Multimodal Unit (GMU)**: Dynamic gating weight $z = \sigma(W_z [H_T; H_A] + b_z)$ allowing the network to adaptively rely on text when audio SNR is low, or rely on prosody when text is ambiguous.
5. **Multi-Task Loss Objective**:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{vishing}} + \lambda_1 \mathcal{L}_{\text{persuasion}} + \lambda_2 \mathcal{L}_{\text{emotion}} - \lambda_3 \mathcal{L}_{\text{domain}}$$
   The auxiliary persuasion and emotion heads provide interpretability and force the latent space to represent semantic intent rather than acoustic surface noise.

---

## 3. Addressing the Synthetic Data & Validity Bias Challenge (RQ3)

In VISHGUARD, all voices were produced by **a single neural TTS engine per language** mixed with synthetic ambient noise. Without intervention, deep neural networks will learn vocoder-specific high-frequency phase signatures and pitch tract artifacts, scoring artificially high on synthetic benchmarks while failing in real-world conditions.

### 3.1 Mitigation & Invariance Engineering

| Defense Technique | Implementation Pipeline | Theoretical Purpose |
|---|---|---|
| **Telephony Bandpass Filtering** | 8th-order Butterworth filter ($300\,\text{Hz} - 3,400\,\text{Hz}$). | Strips all high-frequency neural vocoder artifacts ($>4\,\text{kHz}$) that never exist on cellular/PSTN networks. |
| **Codec Augmentation Pipeline** | Random transcoding via `torchaudio` / `ffmpeg`: G.711 $\mu$-law/A-law, AMR-NB (4.75–12.2 kbps), GSM-FR, Opus. | Simulates realistic carrier compression loss and destroys micro-acoustic synthesizer signatures. |
| **Pitch & Formant Perturbation** | Random pitch shifting ($\pm 3$ semitones) and vocal tract length perturbation (VTLP). | Breaks the single-speaker pitch-tract correlation inherent to the TTS voice model. |
| **Environmental Noise Mixing** | Dynamic SNR mixing ($5\,\text{dB}$ to $20\,\text{dB}$) using MUSAN and DNS-Challenge datasets. | Prevents the model from overfitting to the static ambient loops present in VISHGUARD. |
| **Adversarial Domain Invariance (GRL)** | Gradient Reversal Layer connecting the latent embedding to a language/synthesizer discriminator. | Enforces minimax optimization so the multimodal encoder discards synthesizer signatures. |

### 3.2 Empirical Validity Audit Protocol

```
+-----------------------------------------------------------------------------------------+
|                               VALIDITY AUDIT BENCHMARK                                  |
+--------------------------+------------------------------+-------------------------------+
| Test Condition           | Dataset / Input Stream       | Pass / Fail Criterion         |
+--------------------------+------------------------------+-------------------------------+
| In-Domain Baseline       | VISHGUARD Standard Test Split| Macro-F1 Reference Benchmark  |
| Codec Degradation        | VISHGUARD + G.711 / AMR      | F1 Drop <= 5.0%               |
| Shuffled Lexical Control | Mismatched Audio + Text      | Performance collapses to ~50% |
| Cross-Corpus Transfer    | Zero-shot on ASLC-448 (Real) | Positive Transfer (F1 > 75%)  |
+--------------------------+------------------------------+-------------------------------+
```

---

## 4. Scalability & Standardized Repository Layout

### 4.1 Scalable Feature Extraction (Big Data Architecture)

To support scaling from thousands of calls to enterprise telecommunication volumes:
* **Chunked Columnar Storage (Parquet & Arrow)**: Raw audio, normalized mel-spectrograms, and tokenized tensors are stored in partitioned Apache Parquet / Apache Arrow tables with Zstandard compression.
* **Distributed Batch Extraction (PySpark / Ray Data)**:
  Feature extraction is decoupled into embarrassingly parallel map partitions across distributed workers:
  ```python
  def extract_multimodal_features_partition(iterator):
      """Distributed partition mapper for audio-text feature extraction."""
      import torchaudio
      model = load_frozen_feature_extractor()
      for batch in iterator:
          wav_16k = preprocess_audio(batch["audio_path"])
          ssl_feats = model.extract_audio_features(wav_16k)
          yield {
              "id": batch["id"],
              "audio_features": ssl_feats.numpy(),
              "text": batch["script"],
              "label": batch["type"]
          }
  ```
* **Memory-Mapped Streaming DataLoaders**: PyTorch `IterableDataset` with memory mapping (`mmap`) prevents RAM saturation during high-throughput GPU training.

---

### 4.2 Standardized Repository Folder Architecture

All team members must adhere strictly to the following folder and file conventions. This prevents merge conflicts and guarantees that modules compose seamlessly.

```
VishGuard/
├── configs/                             # Hydra hierarchical configuration root
│   ├── config.yaml                     # Master orchestrator config (P4)
│   ├── model/                          # Sub-configs for each model stream
│   │   ├── text_transformer.yaml       # XLM-RoBERTa / CamemBERT params (P1)
│   │   ├── acoustic_ssl.yaml           # Wav2Vec2 / Whisper SSL params (P2)
│   │   ├── prosodic_net.yaml           # eGeMAPS / BiLSTM params (P3)
│   │   └── cross_attention.yaml        # Multimodal fusion & GMU params (P4)
│   ├── dataset/                        # Dataset schemas & split definitions
│   │   ├── vishguard.yaml              # VISHGUARD schema & label vocabulary
│   │   └── aslc448.yaml                # ASLC-448 validation schema
│   ├── augmentation/                   # Robustness & telephony filters (P4)
│   │   └── telephony_robust.yaml
│   └── trainer/                        # Hardware, optimizers, learning schedules
├── src/                                 # Shared production codebase
│   ├── data/                           # Data ingestion & ETL pipeline
│   │   ├── __init__.py
│   │   ├── text_pipeline.py            # Text normalization & tokenization (P1)
│   │   ├── audio_pipeline.py           # Audio loader, 16kHz resampling, padding (P2)
│   │   ├── augmentations.py            # Bandpass, G.711 codec, noise injection (P4)
│   │   ├── dataset.py                  # PyTorch Dataset for Multimodal Tensors (All)
│   │   └── splits.py                   # Stratified train/val/test generator (All)
│   ├── features/                       # Feature extraction implementations
│   │   ├── __init__.py
│   │   ├── text_encoder.py             # Pretrained transformer wrappers (P1)
│   │   ├── audio_ssl.py                # Wav2Vec2 / Whisper frame extractors (P2)
│   │   └── prosody.py                  # OpenSMILE eGeMAPS & pitch extractors (P3)
│   ├── models/                         # Neural network architectures
│   │   ├── __init__.py
│   │   ├── baseline_text.py            # TF-IDF & XLM-R text classifiers (P1)
│   │   ├── baseline_audio.py           # MFCC & Wav2Vec2 audio classifiers (P2)
│   │   ├── baseline_prosody.py         # BiLSTM / MLP prosody classifier (P3)
│   │   ├── cross_attention.py          # Penaganti Cross-Attention & GMU (P4)
│   │   ├── heads.py                    # Multi-task heads: Persuasion, Emotion, GRL
│   │   └── lightning_module.py         # PyTorch Lightning training harness
│   ├── evaluation/                     # Metric reporting & validation audits
│   │   ├── __init__.py
│   │   ├── metrics.py                  # Macro-F1, EER, AUC-ROC, per-language scores
│   │   └── validity_audit.py           # Out-of-domain evaluation on ASLC-448 (P4)
│   └── utils/                          # Shared utilities
│       ├── __init__.py
│       ├── logging.py                  # MLflow logging & artifact export
│       └── seed.py                     # Deterministic reproducibility seeds
├── tests/                              # Automated PyTest unit & integration tests
│   ├── test_text_pipeline.py           # Tests for text ETL (P1)
│   ├── test_audio_pipeline.py          # Tests for audio ETL (P2)
│   ├── test_prosody_pipeline.py        # Tests for eGeMAPS extraction (P3)
│   └── test_cross_attention.py         # Tests for cross-attention shapes (P4)
├── notebooks/                          # Exploratory Data Analysis & visual reporting
│   ├── 01_eda_text_semantics.ipynb     # Script & n-gram analysis (P1)
│   ├── 02_eda_acoustic_properties.ipynb# Waveform & spectrogram analysis (P2)
│   ├── 03_eda_emotions_behaviors.ipynb # Tone, emotion & silence correlations (P3)
│   └── 04_eda_validity_bias.ipynb      # Synthetic vs ASLC-448 comparison (P4)
├── data/                               # Local data files (tracked via DVC)
│   ├── vishguard/
│   └── arabic_scam/
├── data.dvc                            # DVC pointer manifest
├── pyproject.toml                      # Unified package dependencies & scripts
├── train.py                            # Master Hydra entrypoint for training
└── evaluate.py                         # Master evaluation & error analysis script
```

---

## 5. Team Organization & Collaborative 4-Person Work Breakdown

To ensure **equal workload, identical learning progression, and maximum collaboration**, the team operates via an **End-to-End Modality Stream Matrix**. 

No member is relegated to pure boilerplate: **every member conducts exploratory data analysis, every member builds and trains machine learning models, every member contributes to the engineering pipeline, and every member leads a core research evaluation**.

```mermaid
flowchart TD
    subgraph TEAM["Collaborative Modality Stream Matrix"]
        M1["Member 1: Text & Lexicon<br/>• EDA: Transcripts & N-grams<br/>• Model: XLM-RoBERTa + TF-IDF<br/>• Pipeline: Tokenization & Text ETL<br/>• RQ: Lexical Baseline (RQ1 & RQ2)"]
        M2["Member 2: Acoustic Foundation (SSL)<br/>• EDA: Waveforms & Spectrograms<br/>• Model: Wav2Vec2 XLS-R / Whisper<br/>• Pipeline: Resampling & Dynamic Padding<br/>• RQ: Acoustic Transfer (RQ1 & RQ2)"]
        M3["Member 3: Prosody & Emotion<br/>• EDA: Emotions & Interaction Markers<br/>• Model: eGeMAPS OpenSMILE + BiLSTM<br/>• Pipeline: Prosodic Feature Engine<br/>• RQ: Non-Verbal Complementarity (RQ1)"]
        M4["Member 4: Fusion & Robustness (Lead)<br/>• EDA: Synthetic vs Real Speech (ASLC)<br/>• Model: Cross-Attention Fusion (Penaganti)<br/>• Pipeline: Telephony Codecs & MLflow<br/>• RQ: Validity Bias & Artifacts (RQ3)"]
    end

    M1 --> SPLIT["Unified Stratified Split Contract<br/>(splits.json - 70/15/15)"]
    M2 --> SPLIT
    M3 --> SPLIT
    M4 --> SPLIT

    SPLIT --> MLFLOW["Shared MLflow Tracking Server<br/>(Macro-F1, AUC, Loss per Language)"]
    MLFLOW --> INTEGRATED_SYS["State-of-the-Art VishGuard Multimodal System"]
```

---

### 5.1 Member Roles and Deliverables Matrix

| Team Member | Modality Domain | 1. Exploratory Data Analysis (EDA) | 2. Model Architecture Ownership | 3. Engineering / Pipeline Contribution | 4. Research Question (RQ) Lead |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Member 1** | **Text & Lexical Semantics** | Script analysis, n-gram TF-IDF distribution, linguistic markers across EN/FR/AR, lexical urgency indicators. | • TF-IDF + Logistic Regression<br/>• Multilingual Transformer (`xlm-roberta-base`)<br/>• Multi-label persuasion heads | `src/data/text_pipeline.py`<br/>`src/features/text_encoder.py`<br/>`configs/model/text_transformer.yaml` | **RQ1 (Lexical Baseline)** & **RQ2 (Cross-Lingual Text Transfer)** |
| **Member 2** | **Acoustic Foundation (SSL)** | Sampling rate audits, waveform distributions, duration histograms, spectral energy, ambient noise SNR analysis. | • MFCC mean/std + Logistic Regression<br/>• SSL Speech Model (`wav2vec2-large-xlsr-53` or Whisper) with temporal pooling | `src/data/audio_pipeline.py`<br/>`src/features/audio_ssl.py`<br/>`configs/model/acoustic_ssl.yaml` | **RQ1 (Acoustic Baseline)** & **RQ2 (Acoustic Cross-Speaker Transfer)** |
| **Member 3** | **Prosody, Emotion & Stance** | Correlation between labels (`emotion`, `tone`, `behavior`) and acoustic contours ($F_0$, jitter, shimmer, silence pauses). | • eGeMAPS 88-parameter OpenSMILE extractor + BiLSTM / MLP<br/>• Wav2Vec2-Emotion transfer model | `src/features/prosody.py`<br/>`src/models/baseline_prosody.py`<br/>`configs/model/prosodic_net.yaml` | **RQ1 (Complementary Non-Verbal Value)** & Explainable Persuasion Scoring |
| **Member 4** | **Multimodal Fusion & Robustness** | Comparative EDA: VISHGUARD (synthetic TTS) vs. ASLC-448 (real-world speech dialogues); vocoder shortcut analysis. | • Cross-Attention Multimodal Model (Penaganti et al., 2026)<br/>• Gated Multimodal Unit (GMU)<br/>• Adversarial Domain GRL Head | `src/data/augmentations.py`<br/>`src/models/cross_attention.py`<br/>`src/evaluation/validity_audit.py`<br/>MLflow & Hydra Setup | **RQ3 (Validity Bias, TTS Vocoder Invariance & Real-World Generalization)** |

---

### 5.2 Detailed Role Specifications

#### 👤 Member 1: Text & Lexical Semantics Specialist
* **EDA Notebook (`notebooks/01_eda_text_semantics.ipynb`):**
  * Profile vocabulary size, average sentence lengths, and token type-token ratios across English, French, and Arabic.
  * Extract top predictive n-grams (1-gram, 2-gram, 3-gram) that distinguish fraudulent from legitimate calls.
  * Measure cross-lingual lexical alignment (do Arabic scam scripts mirror English social engineering formulas?).
* **Models to Implement (`src/models/baseline_text.py`):**
  * Baseline 1: TF-IDF character/word n-grams + Logistic Regression (matches baseline in Zenodo documentation).
  * Baseline 2: Fine-tuned `xlm-roberta-base` with sequence classification head.
  * Persuasion Head: Multi-label classification branch predicting the 5 persuasion strategies.
* **Pipeline Module (`src/data/text_pipeline.py` & `src/features/text_encoder.py`):**
  * Text cleaning, Arabic diacritic stripping, subword tokenization caching using Hugging Face datasets.

---

#### 👤 Member 2: Acoustic Foundation (SSL) Specialist
* **EDA Notebook (`notebooks/02_eda_acoustic_properties.ipynb`):**
  * Analyze audio properties: file duration distribution ($\mu=21.74\,\text{s}$), sampling rate variations (24k, 44.1k, 48k), clipping, and loudness (EBU R128).
  * Compute and plot log-mel spectrograms for representative fraudulent and legitimate calls.
  * Quantify the impact of ambient noise mixing levels (SNR) on speech clarity.
* **Models to Implement (`src/models/baseline_audio.py`):**
  * Baseline 1: 13/40-dimensional MFCCs (mean and std pooled) + Logistic Regression / SVM.
  * Baseline 2: Self-supervised speech representations using `wav2vec2-large-xlsr-53` or `openai/whisper-small` (encoder only), pooling frames to utterance-level embeddings.
* **Pipeline Module (`src/data/audio_pipeline.py` & `src/features/audio_ssl.py`):**
  * Robust audio loader, 16 kHz mono resampling, dynamic batch collation and padding/truncation to ensure consistent tensor shapes for GPU training.

---

#### 👤 Member 3: Prosody, Emotion & Behavioral Specialist
* **EDA Notebook (`notebooks/03_eda_emotions_behaviors.ipynb`):**
  * Analyze label distributions: why do fraudulent calls have high `fear` (784) and `authority` (1,036) while legitimate calls have high `neutral` (883) and `friendly` (494)?
  * Correlate annotated behaviors (`irregular_speech`, `long_silence`, `interruptions`) with measurable acoustic metrics (pause duration > 800ms, pitch standard deviation).
* **Models to Implement (`src/models/baseline_prosody.py`):**
  * Feature-based model: Extract 88-dimensional eGeMAPS acoustic parameter set using `opensmile` and train a 3-layer BiLSTM or MLP classifier.
  * Auxiliary Emotion Stance Classifier: Multi-class emotion classifier predicting perceived caller stance.
* **Pipeline Module (`src/features/prosody.py`):**
  * High-throughput OpenSMILE extractor producing normalized tabular feature matrices stored in Parquet format.

---

#### 👤 Member 4: Multimodal Fusion & Robustness Specialist (Lead Integrator)
* **EDA Notebook (`notebooks/04_eda_validity_bias.ipynb`):**
  * Conduct cross-corpus comparison between VISHGUARD (synthetic single-voice TTS) and ASLC-448 (real-world natural conversations).
  * Perform spectral inspection above 4 kHz to detect vocoder synthesis regularities that could cause validity bias.
* **Models to Implement (`src/models/cross_attention.py` & `src/models/heads.py`):**
  * Multimodal Cross-Attention Network: Cross-modal attention blocks combining Member 1's text embeddings, Member 2's acoustic SSL frames, and Member 3's prosodic features.
  * Gated Multimodal Unit (GMU) for dynamic modality weighting based on channel reliability.
  * Gradient Reversal Layer (GRL) domain discriminator to penalize language/synthesizer-specific features.
* **Pipeline & MLOps Module (`src/data/augmentations.py` & MLOps Infrastructure):**
  * Telephony audio degradation transforms: Butterworth bandpass filtering (300–3400 Hz), G.711 / AMR codec emulation.
  * Central Hydra orchestration (`train.py`, `configs/config.yaml`) and MLflow tracking server setup.

---

### 5.3 Git Branching & Collaboration Protocol

To ensure clean code integration, all members follow this Git branch convention:

```
main (Protected: tested, production-ready code)
 └── develop (Integration branch for all PRs)
      ├── feat/text-pipeline-m1        (Member 1: Text ETL & XLM-R)
      ├── feat/audio-ssl-m2           (Member 2: Audio ETL & Wav2Vec2)
      ├── feat/prosody-emotion-m3     (Member 3: OpenSMILE & Emotion Head)
      └── feat/multimodal-fusion-m4   (Member 4: Cross-Attention & Augmentations)
```

#### Shared Ground-Truth Contract
1. **Splits Determinism**: All members must evaluate on `src/data/splits.json` generated using stratified sampling (70% train, 15% validation, 15% test) preserving language and fraud/legit balance.
2. **Standard Evaluation Metrics**: Every model must log to MLflow:
   * Overall Accuracy and Macro-F1
   * Per-language Macro-F1 (`F1_en`, `F1_fr`, `F1_ar`)
   * Receiver Operating Characteristic Area Under Curve (AUC-ROC) and Equal Error Rate (EER)

---

## 6. Prioritized Sprint 1 Implementation Roadmap

```mermaid
gantt
    title 4-Person Sprint 1 Implementation Roadmap (Weeks 1-2)
    dateFormat  YYYY-MM-DD
    section Shared Foundation
    Scaffold repo & Hydra/MLflow configs (M4)           :2026-11-08, 2d
    Generate stratified splits.json (All)               :2026-11-09, 1d
    section Parallel Modality Work
    Text Pipeline & XLM-R Baseline (M1)                 :2026-11-10, 4d
    Audio Pipeline & Wav2Vec2 Baseline (M2)             :2026-11-10, 4d
    OpenSMILE eGeMAPS & Prosody Baseline (M3)          :2026-11-10, 4d
    Telephony Codecs & Bandpass Filters (M4)            :2026-11-10, 4d
    section Integration & Review
    Assemble Cross-Attention Fusion (M4 + All)          :2026-11-14, 4d
    Cross-corpus Validity Audit on ASLC-448 (All)       :2026-11-18, 3d
```

### Action Items for Sprint 1

1. **Task 1.1 — Repository Scaffolding & Configs (Lead: M4, Approved by All)**:
   * Populate `configs/` hierarchy and `pyproject.toml`.
   * Initialize local MLflow experiment `vishguard-detection`.
2. **Task 1.2 — Stratified Split Generation (`src/data/splits.py`)**:
   * Generate `splits.json` ensuring 70% train, 15% val, 15% test stratified by both `language` and `type`.
3. **Task 1.3 — Parallel Unimodal Baseline Sprints**:
   * **M1:** Run and log TF-IDF and XLM-RoBERTa text baselines.
   * **M2:** Run and log MFCC and Wav2Vec2-XLSR acoustic baselines.
   * **M3:** Run and log eGeMAPS OpenSMILE prosody baselines.
   * **M4:** Test telephony codec transformations and bandpass filtering on audio inputs.
4. **Task 1.4 — Cross-Attention Multimodal Model Integration (`src/models/cross_attention.py`)**:
   * Connect text, acoustic, and prosodic embeddings into the Penaganti cross-attention block.
5. **Task 1.5 — Sprint Review & RQ Evaluation**:
   * **RQ1 Review:** Compare unimodal baselines (M1, M2, M3) against initial multimodal concatenation.
   * **RQ3 Audit:** Benchmark performance drop when testing models on real-world ASLC-448 conversations.
