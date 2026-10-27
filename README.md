# VishGuard — Dataset Repository

Datasets for building **VishGuard**, an application that detects vishing (voice phishing / phone scam) calls and notifies users in real time. All data here is **defensive-security research data**: synthetic or publicly shared datasets intended for training and evaluating scam-detection models. It must not be used to conduct fraud, impersonation, or automated scam calling.

The data files themselves are **not stored in git** — they are tracked with [DVC](https://dvc.org) and hosted on S3. Clone this repo, then run `dvc pull` to download everything in `data/`.

---

## Repository structure

```
VishGuard/
├── data/
│   ├── vishguard/                          # Main multilingual synthetic corpus
│   │   ├── audio/                          # 3,059 WAV calls (16 kHz, 16-bit PCM, mono)
│   │   ├── transcripts/                    # 3,059 aligned .txt transcripts
│   │   ├── annotations_with_audio.json     # ★ MAIN annotation file — use this for training
│   │   ├── vishguard_data.json             # Earlier metadata revision (pre-noise-mixing)
│   │   └── documentation/                  # Dataset license, README, baseline protocols
│   │
│   └── arabic_scam/                        # Arabic conversational scam dataset
│       ├── arabic_scam_dataset_complete.xlsx   # Master text table (448 conversations)
│       └── audio/
│           ├── scam/                       # 233 scam WAV calls
│           ├── not_scam/                   # 189 legitimate WAV calls
│           ├── dataset_with_audio.xlsx     # Text table + audio paths (use for multimodal work)
│           └── audio_metadata.csv          # Slim index of the WAV files
├── data.dvc                                # DVC pointer file (in git)
└── README.md
```

---

## Dataset 1 — VISHGUARD multilingual synthetic corpus

> Source: Hmimou, Y., Tabaa, M., Khiat, A. & Hidila, Z., *VISHGUARD: A multilingual synthetic speech dataset for vishing and social-engineering detection* — https://doi.org/10.5281/zenodo.17938406

**3,059 synthetic phone-call recordings** in three languages — English (1,065), Arabic (998), French (996) — balanced almost perfectly between **1,530 fraudulent** and **1,529 legitimate** calls. All voices are fully synthetic (one neural TTS voice per language) with controlled ambient-noise mixing at varying SNR. Durations run 10–38 seconds (avg ≈ 22 s). Filenames encode the labels, e.g. `lot10_ar_fraud_906.wav`, `lot1_en_legit_001.wav`.

### Files and their roles

| File | Role |
|---|---|
| `annotations_with_audio.json` | **The authoritative label file.** One record per call with class label, language, text, and all annotations. Train and evaluate against this. |
| `vishguard_data.json` | Same 3,059 records in an earlier revision whose durations reflect raw TTS output **before** ambient-noise mixing. Redundant — kept for provenance only. |
| `audio/` | The final mixed WAV files referenced by the annotation file. |
| `transcripts/` | Plain-text transcripts, one per audio file (same basename). |
| `documentation/` | Original dataset license, README, third-party audio license manifest, and baseline experiment protocols/splits. |

### Annotation schema (one record in `annotations_with_audio.json`)

```json
{
  "id": "lot1_en_fraud_001",
  "type": "fraudulent",              // ← target label: "fraudulent" | "legitimate"
  "language": "en",                  // "en" | "fr" | "ar"
  "script": "Attention, your bank account has been locked...",
  "duration": 21.01,
  "emotion": ["fear", "authority"],
  "tone": ["threat", "authoritative"],
  "persuasion_patterns": ["threat", "urgency", "authority"],
  "behavior": ["irregular_speech", "interruptions"],
  "metadata": { "words_count": 115, "audio_path": "audio/lot1/en_fraud_001.wav" }
}
```

**Label vocabulary:**

- `persuasion_patterns` — `urgency` (1,497), `scarcity` (1,427), `threat` (1,136), `authority` (1,034), `reward` (659)
- `behavior` — `irregular_speech`, `long_silence`, `interruptions`
- `emotion` — fear, authority, neutral, urgency, excitement, calm, friendly, anxiety, …

### How to use it

- **Binary vishing detection** — train a text classifier on `script` → `type` (see the baselines in `documentation/baselines/`), an audio classifier on the WAVs, or a multimodal model on both.
- **Explainable alerts for the VishGuard app** — the `persuasion_patterns` labels are ideal training targets for a tactic detector, so the app can warn users *why* a call is suspicious ("uses urgency + authority pressure").
- **Multilingual robustness** — evaluate per language to confirm the detector works across en/fr/ar before deployment.
- **Noise robustness** — ambient noise was mixed at controlled SNRs; use `documentation/baselines/baseline_protocols.csv` for comparable splits.

---

## Dataset 2 — Arabic conversational scam dataset (ASLC-448)

Real-conversation-style **Arabic (Egyptian and Jordanian dialect) scam vs. legitimate dialogues**, complementing the synthetic corpus with dialectal, multi-turn Arabic.

### Files and their roles

| File | Role |
|---|---|
| `arabic_scam_dataset_complete.xlsx` | **Master text table** (448 conversations): full dialogue, turn-by-turn caller/receiver turns, labels, dialect, and 5 numeric risk scores. No audio linkage — use for text-only work. |
| `audio/dataset_with_audio.xlsx` | Same table **plus `audio_path` and `audio_duration`** columns, joining each conversation to its WAV. Use this for audio or multimodal training. |
| `audio/audio_metadata.csv` | Slim WAV index (`conversation_id, audio_path, duration_sec, label, dialect`) — handy for audio-only DataLoaders. |
| `audio/scam/`, `audio/not_scam/` | The WAV files: 233 scam + 189 legitimate calls. |

### Key columns in the xlsx tables

- **Labels:** `label` (`scam` / `not_scam`), `label_binary` (0/1), `category` (e.g. government_legitimate, delivery_legitimate, …)
- **Dialect:** `Egyptian` / `Jordanian`
- **Risk scores (0–n per conversation):** `urgency_score`, `threat_score`, `financial_pressure_score`, `impersonation_score`, `sensitive_info_requests`

### How to use it

- **Arabic dialect robustness testing** — evaluate a detector trained on the synthetic corpus here to measure transfer to real dialectal Arabic before shipping.
- **Severity scoring** — the five risk-score columns are graded (not binary) signals, ideal for training a severity regressor so VishGuard notifications can distinguish "high risk" from "suspicious".
- **Turn-level detection** — the caller/receiver turn columns support early-detection experiments: how few caller turns are needed to flag a scam?

---

## Working with this repository (DVC)

The data lives on S3, versioned through DVC. Standard workflow:

```bash
git clone <repo-url> && cd VishGuard
dvc pull                 # download the full dataset from the S3 remote
```

After adding or changing data:

```bash
dvc add data             # re-hash and update data.dvc
git add data.dvc && git commit -m "Update dataset"
dvc push                 # upload new/changed files to S3
```

`dvc push`/`dvc pull` need AWS credentials with read/write access to the bucket (from `aws configure`, environment variables, or SSO). Data files are listed in `.gitignore` — never commit raw audio or large JSONs to git.

## Responsible use

Both datasets are released for **defensive research only**: detection, benchmarking, education, and awareness. Do not use them to build or optimize fraud, impersonation, or social-engineering tooling.
