# VISHGUARD Text EDA Notebooks Design

**Date:** 2026-11-10
**Status:** Approved for planning
**Scope:** Text-only exploratory data analysis

## 1. Purpose

Create one independently runnable text EDA notebook for each available
dataset. The notebooks will establish verified schema, quality, distribution,
and leakage observations before preprocessing, splitting, or modeling begins.

## 2. Deliverables

### `notebooks/01_vishguard_text_eda.ipynb`

Primary source:
`data/vishguard/annotations_with_audio.json`.

The notebook will inspect the authoritative annotation records and analyze:

- record and field structure;
- ID and text completeness;
- target-label and language distributions;
- character and Unicode-aware word counts;
- text-length distributions by target and language;
- simple token frequencies by target;
- exact duplicate text and conflicting-label duplicates;
- annotations or identifiers that may leak the target label.

The earlier `data/vishguard/vishguard_data.json` revision will not be treated
as the authoritative source. It may be mentioned only to explain why it is
excluded.

### `notebooks/02_aslc448_text_eda.ipynb`

Primary source:
`data/arabic_scam/arabic_scam_dataset_complete.xlsx`.

The notebook will inspect the master text table and analyze:

- workbook sheet and column structure;
- conversation ID and text completeness;
- target-label, dialect, and category distributions where present;
- character and Unicode-aware word counts;
- text-length distributions by target and dialect;
- simple token frequencies by target;
- exact duplicate conversations and conflicting-label duplicates;
- risk scores, category fields, identifiers, or derived columns that may leak
  the target label.

The audio-linked workbook and audio metadata CSV will not be used for this
text-only phase.

## 3. Notebook Structure

Both notebooks will follow the same readable sequence while keeping
dataset-specific logic local:

1. Objective and scope.
2. Imports and repository-relative path resolution.
3. Data loading with explicit missing-file errors.
4. Schema and sample-shape inspection.
5. Data-quality checks.
6. Label and subgroup distributions.
7. Text-length analysis.
8. Simple token-frequency analysis.
9. Duplicate and leakage checks.
10. Verified findings, limitations, and next steps.

Small loader and analysis snippets may be repeated between notebooks. No
shared utility module will be introduced until repeated logic proves stable
and is needed by later pipelines.

## 4. Analysis Rules

- Use Unicode-aware text handling suitable for Arabic, French, and English.
- Separate missing values from blank or whitespace-only text.
- Report counts and proportions together where useful.
- Do not infer causality from token or label distributions.
- Do not present annotation fields as safe model inputs without leakage
  review.
- Do not calculate or report model performance.
- Do not create train, validation, or test splits in these notebooks.
- Do not load or inspect audio files.
- Do not write derived datasets or mutate source files.

## 5. Dependencies

Prefer the existing environment and common notebook packages. The intended
minimum is:

- Python standard library;
- pandas for JSON/table loading and aggregation;
- matplotlib for plots;
- openpyxl only as the Excel engine required by pandas.

No NLP framework, tokenizer package, language model, or additional plotting
library will be added solely for this phase. If a required minimum dependency
is missing, implementation will report it rather than silently substituting a
different data source.

## 6. Output and Reproducibility

- Paths will resolve from the repository root or notebook directory without
  relying on a user-specific absolute path.
- Each notebook must run independently from top to bottom.
- Displayed values must be computed from the current local data, not copied
  from project prose.
- Plot labels and tables must identify the relevant target and subgroup.
- Notebook execution outputs are not authoritative experiment records and may
  be stripped by the repository's `nbstripout` hook.
- Any later published findings must record the Git revision and DVC data hash.

## 7. Error Handling

The notebooks will fail early with clear messages when:

- the expected source file is unavailable;
- the input cannot be parsed;
- no usable text or target column can be identified;
- required columns documented by the selected source are absent.

Optional subgroup columns will be reported as unavailable rather than causing
the entire notebook to fail.

## 8. Verification

Implementation is complete when:

1. Both notebook files are valid notebook JSON.
2. Each notebook uses only its specified primary source.
3. All analysis values are computed in notebook cells.
4. Both notebooks execute top to bottom in the available environment, or a
   missing minimum dependency is reported precisely.
5. No audio files, source datasets, DVC configuration, or model code change.
6. Duplicate and leakage checks are present in both notebooks.
7. Git whitespace and configured notebook checks pass.

## 9. Non-Goals

- Audio EDA or audio preprocessing.
- Text normalization for training.
- Feature engineering, embeddings, or modeling.
- Dataset splitting or model evaluation.
- Shared production EDA libraries.
- Committing generated reports or modified dataset files.
