"""VISHGUARD records + the shared split contract (src/data/splits.json), as a DataFrame.

One row per call, in the order of annotations_with_audio.json:
    id, y (1 = fraudulent), language, lot, duration, script, split (train / val / test)

`split` comes ONLY from src/data/splits.json (leakage-safe: near-duplicate scripts stay in one split).
`old_random_split()` rebuilds the naive 70/15/15 split used before (stratified language x label, seed 42),
only to MEASURE how much script duplicates inflate scores. Never use it to report results.

Torch-free on purpose (dataset.py needs torchaudio), so text models and CPU tools can use it anywhere.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANNOTATIONS = ROOT / "data" / "vishguard" / "annotations_with_audio.json"
SPLITS = ROOT / "src" / "data" / "splits.json"
ARTIFACTS = ROOT / "artifacts"


def load_meta(annotations: str | Path = ANNOTATIONS, splits: str | Path = SPLITS) -> pd.DataFrame:
    recs = json.loads(Path(annotations).read_text(encoding="utf-8"))
    sp = json.loads(Path(splits).read_text(encoding="utf-8"))
    id_split = {i: s for s in ("train", "val", "test") for i in sp[s]}
    df = pd.DataFrame({
        "id": [r["id"] for r in recs],
        "y": [int(r["type"] == "fraudulent") for r in recs],
        "language": [r["language"] for r in recs],
        "lot": [r["id"].split("_")[0] for r in recs],
        "duration": pd.to_numeric([r.get("duration") for r in recs], errors="coerce"),
        "script": [r["script"] for r in recs],
    })
    df["split"] = df.id.map(id_split)
    assert df.split.notna().all(), "some records are missing from splits.json"
    return df


def old_random_split(df: pd.DataFrame, seed: int = 42) -> pd.Series:
    """The naive split used before adopting splits.json (leaky: identical scripts in train and test)."""
    from sklearn.model_selection import train_test_split
    strat = df.language + "_" + df.y.astype(str)
    tr, tmp = train_test_split(df.index, test_size=0.30, stratify=strat, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat[tmp], random_state=seed)
    out = pd.Series("train", index=df.index)
    out[va], out[te] = "val", "test"
    return out


def fingerprint(ids) -> str:
    """md5 of the sorted ids: identical on every machine <=> identical split."""
    return hashlib.md5(",".join(sorted(ids)).encode()).hexdigest()[:12]


def split_masks(df: pd.DataFrame, col: str = "split"):
    tr, va, te = (df[col].to_numpy() == s for s in ("train", "val", "test"))
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    return tr, va, te


def best_threshold(y, p) -> float:
    """Decision threshold with the best macro-F1 on VALIDATION (never on test)."""
    from sklearn.metrics import f1_score
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    return float(grid[np.argmax([f1_score(y, p >= t, average="macro") for t in grid])])
