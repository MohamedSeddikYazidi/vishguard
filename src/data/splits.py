"""Leakage-safe stratified 70/15/15 split generator for VISHGUARD.

Why groups: ~25% of scripts are exact duplicates and many more are near-duplicates
(same template, small wording changes). A plain stratified split would put copies of
the same script in train and test and inflate every score. We cluster near-duplicates
per language (char TF-IDF cosine >= threshold) and keep each cluster in ONE split,
while stratifying by language x label.

Usage (from repo root):
    python src/data/splits.py
    python src/data/splits.py --threshold 0.9 --seed 7
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold


def build_groups(records: list[dict], threshold: float = 0.85) -> np.ndarray:
    """Cluster near-duplicate scripts within each language; return a group id per record."""
    groups = np.full(len(records), -1, dtype=int)
    next_id = 0
    for lang in sorted({r["language"] for r in records}):
        idx = [i for i, r in enumerate(records) if r["language"] == lang]
        texts = [records[i]["script"] for i in idx]
        tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
        sim = (tfidf @ tfidf.T).toarray()
        _, labels = connected_components(csr_matrix(sim >= threshold), directed=False)
        groups[idx] = labels + next_id
        next_id += labels.max() + 1
    return groups


def make_splits(records: list[dict], seed: int = 42, threshold: float = 0.85,
                n_folds: int = 20, n_test: int = 3, n_val: int = 3) -> dict:
    """With 20 folds: 3 test + 3 val + 14 train = 15% / 15% / 70%."""
    groups = build_groups(records, threshold)
    strata = np.array([f'{r["language"]}|{r["type"]}' for r in records])
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(records), dtype=int)
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(records)), strata, groups)):
        fold[test_idx] = k
    names = np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))

    # Hard guarantee: no group appears in more than one split.
    for g in np.unique(groups):
        assert len(set(names[groups == g])) == 1, f"group {g} leaks across splits"

    out = {"meta": {"seed": seed, "threshold": threshold, "n_groups": int(len(np.unique(groups))),
                    "largest_group": int(np.bincount(groups).max())}}
    for s in ("train", "val", "test"):
        out[s] = [records[i]["id"] for i in range(len(records)) if names[i] == s]
    return out


def report(records: list[dict], splits: dict) -> None:
    by_id = {r["id"]: r for r in records}
    m = splits["meta"]
    print(f"groups: {m['n_groups']} (from {len(records)} records), largest group: {m['largest_group']}")
    if m["largest_group"] > 0.05 * len(records):
        print("WARNING: a giant cluster exists (chaining). Raise --threshold (e.g. 0.92) to avoid skewed splits.")
    for s in ("train", "val", "test"):
        c = Counter(f'{by_id[i]["language"]}/{by_id[i]["type"]}' for i in splits[s])
        print(f"{s:5s} n={len(splits[s]):4d} ({len(splits[s]) / len(records):.1%})  {dict(sorted(c.items()))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="data/vishguard/annotations_with_audio.json")
    ap.add_argument("--out", default="src/data/splits.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    records = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    splits = make_splits(records, seed=args.seed, threshold=args.threshold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(splits, indent=1), encoding="utf-8")
    report(records, splits)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()