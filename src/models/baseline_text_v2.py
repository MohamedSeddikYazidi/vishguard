"""[v2: adds --max-words length control] Text baseline: TF-IDF (word 1-2grams + char 2-5grams) + Logistic Regression.

    python -m src.models.baseline_text_v2                 # leakage-safe grouped splits (the real result)
    python -m src.models.baseline_text_v2 --max-words 20  # length-controlled
    python -m src.models.baseline_text_v2 --random-split  # naive split, to MEASURE how much leakage inflates scores
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src.evaluation.metrics import evaluate, save_results


def make_model(C: float) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(C=C, max_iter=3000))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="data/vishguard/annotations_with_audio.json")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--random-split", action="store_true", help="ignore splits.json (leaky; for comparison only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-words", type=int, default=None,
                    help="keep only the first N words of every script (length control; shortest scripts have 23 words)")
    args = ap.parse_args()

    df = pd.DataFrame(json.loads(Path(args.annotations).read_text(encoding="utf-8")))
    df["y"] = (df["type"] == "fraudulent").astype(int)
    if args.max_words:
        df["script"] = df["script"].str.split().str[: args.max_words].str.join(" ")

    if args.random_split:
        strata = df["language"] + "|" + df["type"]
        tr_idx, rest = train_test_split(df.index, test_size=0.30, stratify=strata, random_state=args.seed)
        va_idx, te_idx = train_test_split(rest, test_size=0.5, stratify=strata[rest], random_state=args.seed)
        name = "text_tfidf_lr_RANDOM"
    else:
        sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
        by_id = df.set_index("id")
        tr_idx, va_idx, te_idx = (by_id.index.get_indexer(sp[s]) for s in ("train", "val", "test"))
        df = by_id.reset_index()
        name = "text_tfidf_lr"
    if args.max_words:
        name += f"_w{args.max_words}"
    tr, va, te = df.loc[tr_idx], df.loc[va_idx], df.loc[te_idx]

    best = None
    for C in (0.1, 1, 10, 100):  # tuned on val only
        m = make_model(C).fit(tr["script"], tr["y"])
        f1 = evaluate(va["y"], m.predict_proba(va["script"])[:, 1])["macro_f1"]
        print(f"C={C:<6} val macro-F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, m)
    _, C, model = best

    for split, d in (("val", va), ("test", te)):
        res = evaluate(d["y"], model.predict_proba(d["script"])[:, 1], d["language"])
        print(f"\n[{name}] {split}: {res}")
        save_results(name, split, res, {"C": C, "random_split": args.random_split, "max_words": args.max_words})


if __name__ == "__main__":
    main()