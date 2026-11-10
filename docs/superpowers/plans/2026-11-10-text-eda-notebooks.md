# Text EDA Notebooks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one independently runnable, text-only EDA notebook for the VISHGUARD corpus and one for ASLC-448.

**Architecture:** Each notebook is self-contained and reads one authoritative dataset source through a repository-relative path. A small standard-library test file validates notebook structure, compiles every code cell, enforces the text-only boundary, and executes each notebook when its minimum dependencies are available.

**Tech Stack:** Python standard library, Jupyter notebook JSON, pandas, matplotlib, and openpyxl for ASLC-448 Excel loading.

**Spec:** `docs/superpowers/specs/2026-11-10-text-eda-notebooks-design.md`

## Global Constraints

- Create exactly `notebooks/01_vishguard_text_eda.ipynb` and `notebooks/02_aslc448_text_eda.ipynb` as analysis deliverables.
- Use `data/vishguard/annotations_with_audio.json` as the only VISHGUARD source.
- Use `data/arabic_scam/arabic_scam_dataset_complete.xlsx` as the only ASLC-448 source.
- Do not load or inspect audio files.
- Do not create splits, features, models, metrics, or derived datasets.
- Use Unicode-aware text handling for Arabic, French, and English.
- Compute findings from local data; do not copy statistics from project prose.
- Keep dataset-specific logic inside each notebook; do not create shared EDA utilities.
- Do not install dependencies without explicit user approval.
- Preserve the existing untracked `AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/PROJECT_OVERVIEW.md` files.

---

## File Map

- Create `notebooks/01_vishguard_text_eda.ipynb`: VISHGUARD text schema, quality, distribution, duplicate, and leakage analysis.
- Create `notebooks/02_aslc448_text_eda.ipynb`: ASLC-448 text schema, quality, distribution, duplicate, and leakage analysis.
- Create `tests/test_text_eda_notebooks.py`: standard-library structural, compilation, boundary, and optional execution checks for both notebooks.
- Create `tests/run_notebook.py`: minimal standard-library notebook code-cell runner used only for reproducible execution checks.

### Task 1: VISHGUARD text EDA notebook

**Files:**
- Create: `tests/test_text_eda_notebooks.py`
- Create: `tests/run_notebook.py`
- Create: `notebooks/01_vishguard_text_eda.ipynb`

**Interfaces:**
- Consumes: `data/vishguard/annotations_with_audio.json`, a JSON list whose records include `id`, `script`, `type`, `language`, `persuasion_patterns`, `behavior`, `emotion`, and `tone`.
- Produces: a valid notebook with code cells that define `ROOT`, `SOURCE`, `df`, `text_profile`, `duplicate_summary`, and `leakage_summary`.

- [ ] **Step 1: Write the failing notebook contract test**

Create `tests/test_text_eda_notebooks.py` with standard-library helpers and the VISHGUARD contract:

```python
import json
import os
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_notebook(relative_path: str) -> dict:
    path = ROOT / relative_path
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def joined_source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def compile_code_cells(notebook: dict, relative_path: str) -> None:
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        compile(source, f"{relative_path}:cell-{index}", "exec")


class TextEdaNotebookTests(unittest.TestCase):
    def assert_notebook_contract(
        self,
        relative_path: str,
        source_path: str,
        required_terms: tuple[str, ...],
    ) -> None:
        notebook = load_notebook(relative_path)
        self.assertEqual(notebook["nbformat"], 4)
        self.assertGreaterEqual(len(notebook["cells"]), 10)
        source = joined_source(notebook)
        self.assertIn(source_path, source)
        for term in required_terms:
            self.assertIn(term, source)
        for forbidden in ("librosa", "torchaudio", "soundfile", "audio_metadata.csv"):
            self.assertNotIn(forbidden, source)
        compile_code_cells(notebook, relative_path)

    def test_vishguard_notebook_contract(self) -> None:
        self.assert_notebook_contract(
            "notebooks/01_vishguard_text_eda.ipynb",
            "data/vishguard/annotations_with_audio.json",
            (
                "Text completeness",
                "Label and language distributions",
                "Text length",
                "Token frequencies",
                "Duplicate and leakage checks",
            ),
        )


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    unittest.main()
```

Create `tests/run_notebook.py` with the complete execution helper:

```python
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tests/run_notebook.py <notebook-path>")

    notebook_path = (ROOT / sys.argv[1]).resolve()
    if ROOT not in notebook_path.parents:
        raise SystemExit("notebook path must stay inside the repository")
    with notebook_path.open(encoding="utf-8") as handle:
        notebook = json.load(handle)

    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace = {"__name__": "__main__"}
    original_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            exec(compile(source, f"{notebook_path}:cell-{index}", "exec"), namespace)
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the contract test and verify the expected failure**

Run:

```powershell
python -m unittest tests.test_text_eda_notebooks.TextEdaNotebookTests.test_vishguard_notebook_contract -v
```

Expected: `ERROR` with `FileNotFoundError` for
`notebooks/01_vishguard_text_eda.ipynb`.

- [ ] **Step 3: Create the VISHGUARD notebook metadata and narrative cells**

Create a notebook-format 4.5 JSON document with Python 3 kernelspec metadata.
Add Markdown sections in this order:

```markdown
# VISHGUARD text exploratory data analysis

## Objective and scope
## Load the authoritative annotations
## Schema and sample shape
## Text completeness
## Label and language distributions
## Text length
## Token frequencies
## Duplicate and leakage checks
## Verified findings and limitations
```

The scope cell must state that audio, modeling, and dataset splitting are
excluded and that `vishguard_data.json` is not used because it is an earlier
metadata revision.

- [ ] **Step 4: Add repository discovery and authoritative JSON loading**

Add a code cell containing:

```python
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def find_repo_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "data.dvc").is_file():
            return candidate
    raise FileNotFoundError("Could not find repository root containing data.dvc")


ROOT = find_repo_root()
SOURCE = ROOT / "data/vishguard/annotations_with_audio.json"
if not SOURCE.is_file():
    raise FileNotFoundError(f"Missing VISHGUARD annotations: {SOURCE}")

with SOURCE.open(encoding="utf-8") as handle:
    records = json.load(handle)

if not isinstance(records, list) or not records:
    raise ValueError("Expected a non-empty JSON list of annotation records")

df = pd.DataFrame(records)
required = {"id", "script", "type", "language"}
missing_required = sorted(required - set(df.columns))
if missing_required:
    raise ValueError(f"Missing required columns: {missing_required}")

print(f"Source: {SOURCE.relative_to(ROOT)}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
display(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)}))
```

- [ ] **Step 5: Add completeness and distribution analysis**

Add code cells that compute, display, and plot—not hard-code—the following:

```python
text_missing = df["script"].isna()
text_blank = df["script"].fillna("").astype(str).str.strip().eq("")
quality_summary = pd.Series(
    {
        "rows": len(df),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "missing_text": int(text_missing.sum()),
        "blank_text": int(text_blank.sum()),
        "missing_target": int(df["type"].isna().sum()),
        "missing_language": int(df["language"].isna().sum()),
    },
    name="count",
)
display(quality_summary.to_frame())

label_counts = df["type"].value_counts(dropna=False).rename("count")
language_counts = df["language"].value_counts(dropna=False).rename("count")
label_language = pd.crosstab(df["language"], df["type"], margins=True)
display(label_counts.to_frame(), language_counts.to_frame(), label_language)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
label_counts.plot.bar(ax=axes[0], title="Target-label distribution")
language_counts.plot.bar(ax=axes[1], title="Language distribution")
for axis in axes:
    axis.set_ylabel("Records")
    axis.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()
```

- [ ] **Step 6: Add Unicode-aware text length and token analysis**

Use NFKC normalization and Unicode `\w` matching:

```python
WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFKC", str(value)).strip()


def tokenize(value: object) -> list[str]:
    return WORD_RE.findall(normalize_text(value).casefold())


text_profile = df[["id", "type", "language", "script"]].copy()
text_profile["normalized_text"] = text_profile["script"].map(normalize_text)
text_profile["character_count"] = text_profile["normalized_text"].str.len()
text_profile["word_count"] = text_profile["normalized_text"].map(
    lambda value: len(WORD_RE.findall(value))
)

display(
    text_profile.groupby(["type", "language"])[["character_count", "word_count"]]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for label, group in text_profile.groupby("type"):
    group["character_count"].plot.hist(bins=30, alpha=0.5, ax=axes[0], label=str(label))
    group["word_count"].plot.hist(bins=30, alpha=0.5, ax=axes[1], label=str(label))
axes[0].set_title("Character counts by target")
axes[1].set_title("Word counts by target")
for axis in axes:
    axis.legend()
plt.tight_layout()
plt.show()


def top_tokens_by_group(
    frame: pd.DataFrame,
    group_column: str,
    text_column: str,
    limit: int = 20,
) -> pd.DataFrame:
    rows = []
    for group, values in frame.groupby(group_column)[text_column]:
        counts = Counter(
            token for value in values.dropna() for token in tokenize(value)
        )
        rows.extend(
            {group_column: group, "token": token, "count": count}
            for token, count in counts.most_common(limit)
        )
    return pd.DataFrame(rows)


token_frequencies = top_tokens_by_group(df, "type", "script")
display(token_frequencies)
```

The accompanying Markdown must warn that raw token counts retain stopwords
and are descriptive, not model features or evidence of causality.

- [ ] **Step 7: Add duplicate and leakage checks**

Add code that computes exact normalized duplicates and conflicting targets:

```python
duplicate_rows = text_profile[
    text_profile["normalized_text"].ne("")
    & text_profile["normalized_text"].duplicated(keep=False)
].sort_values("normalized_text")

conflicting_texts = (
    duplicate_rows.groupby("normalized_text")["type"].nunique().loc[lambda s: s > 1]
)

duplicate_summary = pd.Series(
    {
        "rows_in_duplicate_text_groups": len(duplicate_rows),
        "unique_duplicated_texts": duplicate_rows["normalized_text"].nunique(),
        "texts_with_conflicting_targets": len(conflicting_texts),
    },
    name="count",
)
display(duplicate_summary.to_frame())

id_label_signal = (
    df["id"].astype(str).str.casefold().str.contains(r"fraud|legit|scam", regex=True)
)
annotation_fields = [
    column
    for column in ("persuasion_patterns", "behavior", "emotion", "tone")
    if column in df.columns
]
annotation_presence = pd.DataFrame(
    {
        column: df[column].map(
            lambda value: (
                bool(value)
                if isinstance(value, (list, tuple, set))
                else pd.notna(value)
            )
        )
        for column in annotation_fields
    }
)
annotation_presence["type"] = df["type"]
leakage_summary = annotation_presence.groupby("type").mean().round(3)
leakage_summary["label_signal_in_id_rate"] = id_label_signal.groupby(df["type"]).mean()
display(leakage_summary)
```

End with Markdown stating that IDs and annotation-derived fields require
explicit exclusion or justification before modeling, and that duplicate
groups must be considered when creating future splits.

- [ ] **Step 8: Run the VISHGUARD contract and execution checks**

Run the contract test from Step 2. Expected: `PASS`.

Then execute all code cells in order:

```powershell
python tests/run_notebook.py notebooks/01_vishguard_text_eda.ipynb
```

Expected: exit code 0, with source and shape printed from local data.

- [ ] **Step 9: Commit the VISHGUARD notebook task**

```powershell
git add tests/test_text_eda_notebooks.py tests/run_notebook.py notebooks/01_vishguard_text_eda.ipynb
git commit -m "feat: add VISHGUARD text EDA notebook"
```

### Task 2: ASLC-448 text EDA notebook

**Files:**
- Modify: `tests/test_text_eda_notebooks.py`
- Create: `notebooks/02_aslc448_text_eda.ipynb`

**Interfaces:**
- Consumes: `data/arabic_scam/arabic_scam_dataset_complete.xlsx`, whose verified first-sheet columns include `conversation_id`, `full_conversation`, `label`, `category`, `dialect`, five risk-score columns, `conversation_length`, `word_count`, and `label_binary`.
- Produces: a valid notebook with code cells that define `ROOT`, `SOURCE`, `df`, `text_profile`, `duplicate_summary`, and `leakage_summary`.

- [ ] **Step 1: Add the failing ASLC-448 contract test**

Add this method to `TextEdaNotebookTests`:

```python
def test_aslc448_notebook_contract(self) -> None:
    self.assert_notebook_contract(
        "notebooks/02_aslc448_text_eda.ipynb",
        "data/arabic_scam/arabic_scam_dataset_complete.xlsx",
        (
            "Text completeness",
            "Label, dialect, and category distributions",
            "Text length",
            "Token frequencies",
            "Duplicate and leakage checks",
        ),
    )
```

- [ ] **Step 2: Run the ASLC contract test and verify the expected failure**

Run:

```powershell
python -m unittest tests.test_text_eda_notebooks.TextEdaNotebookTests.test_aslc448_notebook_contract -v
```

Expected: `ERROR` with `FileNotFoundError` for
`notebooks/02_aslc448_text_eda.ipynb`.

- [ ] **Step 3: Create the ASLC notebook narrative and source boundary**

Create a notebook-format 4.5 JSON document with the same overall structure as
Task 1 and these dataset-specific headings:

```markdown
# ASLC-448 text exploratory data analysis

## Objective and scope
## Load the authoritative text table
## Schema and sample shape
## Text completeness
## Label, dialect, and category distributions
## Text length
## Token frequencies
## Duplicate and leakage checks
## Verified findings and limitations
```

State explicitly that `audio/dataset_with_audio.xlsx`, `audio_metadata.csv`,
and audio directories are excluded from this phase.

- [ ] **Step 4: Add Excel loading and strict schema validation**

Repeat `find_repo_root`, the standard imports, `normalize_text`, `tokenize`,
and `top_tokens_by_group` inside this notebook. Load and validate with:

```python
ROOT = find_repo_root()
SOURCE = ROOT / "data/arabic_scam/arabic_scam_dataset_complete.xlsx"
if not SOURCE.is_file():
    raise FileNotFoundError(f"Missing ASLC-448 text table: {SOURCE}")

try:
    workbook = pd.ExcelFile(SOURCE, engine="openpyxl")
except ImportError as exc:
    raise ImportError(
        "ASLC-448 requires openpyxl to read its .xlsx source. "
        "Install openpyxl in the active notebook environment."
    ) from exc

print(f"Workbook sheets: {workbook.sheet_names}")
df = pd.read_excel(workbook, sheet_name=workbook.sheet_names[0])
required = {"conversation_id", "full_conversation", "label"}
missing_required = sorted(required - set(df.columns))
if missing_required:
    raise ValueError(f"Missing required columns: {missing_required}")

print(f"Source: {SOURCE.relative_to(ROOT)}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
display(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)}))
```

- [ ] **Step 5: Add ASLC completeness, distributions, and text profiles**

Compute the same missing, blank, duplicate-ID, character-count, word-count,
histogram, and token-frequency outputs as Task 1, using:

- ID: `conversation_id`
- Text: `full_conversation`
- Target: `label`
- Subgroups: `dialect` and `category` when present

Required distribution tables are:

```python
label_counts = df["label"].value_counts(dropna=False).rename("count")
display(label_counts.to_frame())

for optional_column in ("dialect", "category"):
    if optional_column in df.columns:
        counts = df[optional_column].value_counts(dropna=False).rename("count")
        display(counts.to_frame())
        display(pd.crosstab(df[optional_column], df["label"], margins=True))
    else:
        print(f"Optional column unavailable: {optional_column}")
```

Group descriptive text-length statistics by `label` and by `dialect` when
available. Use `top_tokens_by_group(df, "label", "full_conversation")` for
the descriptive token table.

- [ ] **Step 6: Add ASLC duplicate and leakage checks**

Compute normalized exact duplicates and conflicting labels using the same
logic as Task 1, substituting ASLC column names.

Create this explicit leakage inventory:

```python
risk_columns = [
    column
    for column in (
        "urgency_score",
        "sensitive_info_requests",
        "financial_pressure_score",
        "threat_score",
        "impersonation_score",
    )
    if column in df.columns
]
derived_or_sensitive_columns = [
    column
    for column in ("label_binary", "category", "conversation_length", "word_count")
    if column in df.columns
]

leakage_summary = pd.DataFrame(
    {
        "column": risk_columns + derived_or_sensitive_columns,
        "reason_for_review": (
            ["risk score may encode target construction"] * len(risk_columns)
            + ["derived or target-adjacent field"] * len(derived_or_sensitive_columns)
        ),
    }
)
display(leakage_summary)
```

The concluding Markdown must state that risk scores, `label_binary`, and
category fields are not approved predictors until their annotation process
and relationship to the target are documented.

- [ ] **Step 7: Run structural checks and resolve the known Excel dependency**

Run the ASLC contract test. Expected: `PASS` without loading the workbook.

Check the runtime dependency:

```powershell
python -c "import openpyxl; print(openpyxl.__version__)"
```

Current verified state on 2026-11-10: `openpyxl` is absent from both the
system Python and repository `venv`.

Request explicit approval before installing it. If approved, install only
`openpyxl` into the Python environment used for notebook execution, then
print and record the installed version in the execution report. Do not add
other packages.

- [ ] **Step 8: Execute the ASLC notebook code cells**

After `openpyxl` is available, run:

```powershell
python tests/run_notebook.py notebooks/02_aslc448_text_eda.ipynb
```

Expected: exit code 0; workbook sheet names, source, and local shape are
printed. If approval to install is denied, report the notebook as structurally
validated but execution-blocked by the missing `openpyxl` dependency.

- [ ] **Step 9: Run both notebook contract tests**

```powershell
python -m unittest tests.test_text_eda_notebooks -v
```

Expected: both contract tests pass.

- [ ] **Step 10: Commit the ASLC notebook task**

```powershell
git add tests/test_text_eda_notebooks.py notebooks/02_aslc448_text_eda.ipynb
git commit -m "feat: add ASLC-448 text EDA notebook"
```

### Task 3: Final repository verification and handoff

**Files:**
- Verify: `notebooks/01_vishguard_text_eda.ipynb`
- Verify: `notebooks/02_aslc448_text_eda.ipynb`
- Verify: `tests/test_text_eda_notebooks.py`
- Verify: `tests/run_notebook.py`

**Interfaces:**
- Consumes: the two completed notebook tasks.
- Produces: verification evidence and an accurate statement of any execution limitation.

- [ ] **Step 1: Validate JSON and compile all code cells**

Run:

```powershell
python -m unittest tests.test_text_eda_notebooks -v
```

Expected: two passing tests.

- [ ] **Step 2: Run repository formatting checks without retaining notebook outputs**

Run:

```powershell
pre-commit run --files notebooks/01_vishguard_text_eda.ipynb notebooks/02_aslc448_text_eda.ipynb tests/test_text_eda_notebooks.py tests/run_notebook.py
```

Expected: all configured hooks pass. If `nbstripout` modifies a notebook,
rerun the command and require a clean second pass.

- [ ] **Step 3: Confirm the diff stays in scope**

Run:

```powershell
git status --short
git diff --check
git diff --stat 9b5f12e..HEAD
```

Expected: notebook/test changes plus the already approved design and plan
documents only; no changes under `data/`, `.dvc/`, model paths, or existing
untracked project files.

- [ ] **Step 4: Report verification accurately**

Report:

- which notebooks were created;
- which source each notebook reads;
- contract-test and pre-commit results;
- whether each notebook executed top to bottom;
- the installed `openpyxl` version, or the precise missing-dependency blocker;
- confirmation that no audio, modeling, splitting, or dataset writes occurred.
