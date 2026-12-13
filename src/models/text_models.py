"""Text models on the shared split: TF-IDF characters, frozen multilingual-e5 (small / base / large),
and the average TF-IDF + e5-small. All see the first 26 words only (length control).

    python -m src.models.text_models                 # shared split (src/data/splits.json) - the real result
    python -m src.models.text_models --old-split     # naive split used before, only to MEASURE leakage
    python -m src.models.text_models --models tfidf e5-small

Protocol (same for every model):
- fit on train (normal variant); decision threshold = best macro-F1 on val (normal variant);
- score the 4 variants of src/data/text_pipeline.py on VAL (used to rank models) and on TEST (reported once);
- metrics from src/evaluation/metrics.py (acc, macro-F1, AUC, EER, F1 per language).

Outputs: artifacts/results/text_<model>[_oldsplit]__{val,test}.json (normal variant, team format)
         artifacts/results/text_robustness[_oldsplit].csv           (every model x variant x val/test)
         artifacts/models/text_<model>.joblib                       (fitted model + val threshold; shared split only)
         artifacts/fusion/text_scores_<model>.csv                   (val + test scores, for late fusion)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.text_pipeline import VARIANTS, variant_texts
from src.data.vishguard_meta import ARTIFACTS, best_threshold, fingerprint, load_meta, old_random_split, split_masks
from src.evaluation.metrics import evaluate, save_results
from src.features.text_encoder import e5_features

ALL = ["tfidf", "e5-small", "e5-base", "e5-large", "tfidf+e5-small"]


def make(name: str):
    if name == "tfidf":
        return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                             LogisticRegression(C=4, max_iter=3000))
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))


def scores_all(name, df, tr, X):
    """Fit `name` on train (normal) and return {variant: score of every call}."""
    if name == "tfidf+e5-small":
        (a, _), (b, _) = scores_all("tfidf", df, tr, X), scores_all("e5-small", df, tr, X)
        return {v: (a[v] + b[v]) / 2 for v in VARIANTS}, None
    m = make(name).fit(X[name]["normal"][tr], df.y.to_numpy()[tr])
    return {v: m.predict_proba(X[name][v])[:, 1] for v in VARIANTS}, m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--old-split", action="store_true", help="naive leaky split, to measure leakage only")
    args = ap.parse_args()

    df = load_meta()
    col, suffix = "split", ""
    if args.old_split:
        df["old"], col, suffix = old_random_split(df), "old", "_oldsplit"
    tr, va, te = split_masks(df, col)
    y, lang = df.y.to_numpy(), df.language.to_numpy()
    print(f"{'old naive' if args.old_split else 'shared'} split: train {tr.sum()} | val {va.sum()} | test {te.sum()} "
          f"| test fingerprint {fingerprint(df.id[te])}")

    X = {"tfidf": {v: np.asarray(variant_texts(df.script, v), dtype=object) for v in VARIANTS}}
    for key in ("e5-small", "e5-base", "e5-large"):
        if any(key in m for m in args.models):
            X[key] = {v: e5_features(df, key, v) for v in VARIANTS}

    rows = []
    for name in args.models:
        sc, model = scores_all(name, df, tr, X)
        thr = best_threshold(y[va], sc["normal"][va])
        for v in VARIANTS:
            for part, mk in (("val", va), ("test", te)):
                r = evaluate(y[mk], sc[v][mk], lang[mk], threshold=thr)
                rows.append({"model": name, "variant": v, "split": part, **r, "threshold": thr})
                if v == "normal":
                    save_results(f"text_{name}{suffix}", part, r, {"threshold_from_val": thr, "n_words": 26})
        f1 = {v: [x for x in rows if x["model"] == name and x["variant"] == v and x["split"] == "test"][0]["macro_f1"]
              for v in VARIANTS}
        print(f"{name:16} thr {thr:.2f} | test F1 " + " · ".join(f"{v} {f:.3f}" for v, f in f1.items()), flush=True)
        if not args.old_split:
            if model is not None:
                (ARTIFACTS / "models").mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": model, "threshold": thr, "n_words": 26, "split": "src/data/splits.json"},
                            ARTIFACTS / "models" / f"text_{name}.joblib")
            (ARTIFACTS / "fusion").mkdir(parents=True, exist_ok=True)
            k = va | te
            pd.DataFrame({"id": df.id[k], "split": df.split[k], "y": y[k], "score": sc["normal"][k],
                          "threshold": thr}).to_csv(ARTIFACTS / "fusion" / f"text_scores_{name}.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(ARTIFACTS / "results" / f"text_robustness{suffix}.csv", index=False)
    piv = out.pivot_table(index="model", columns=["split", "variant"], values="macro_f1")
    rank = piv["val"].mean(1).round(3).sort_values(ascending=False)
    pd.set_option("display.width", 250)
    print("\nmacro-F1 (val = used to rank, test = reported once):")
    print(piv.reindex(columns=list(VARIANTS), level=1).round(3).to_string())
    print("\nranking on VALIDATION (mean macro-F1 over the 4 variants):")
    print(rank.to_string())


if __name__ == "__main__":
    main()
