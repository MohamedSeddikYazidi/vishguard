"""[v2: adds --crop-seconds / --max-words length control] Cross-corpus validity audit: train on synthetic VISHGUARD, test on real-style ASLC-448.

    python -m src.evaluation.eval_aslc_v2                # clean audio
    python -m src.evaluation.eval_aslc_v2 --telephony    # same, with 300-3400 Hz bandpass on both corpora
    python -m src.evaluation.eval_aslc_v2 --crop-seconds 10 --max-words 20   # length-controlled
    python -m src.evaluation.eval_aslc_v2 --cv           # also: in-domain 5-fold CV on ASLC (upper bound)
    python -m src.evaluation.eval_aslc_v2 --text-col <name>   # if the dialogue column is auto-detected wrongly

How to read it: compare "transfer" (VISHGUARD -> ASLC) with "in-domain CV" (ASLC -> ASLC).
A big gap means the model learned VISHGUARD quirks (synthetic voice, templates), not scams.
Threshold-free metrics (AUC, EER) are more trustworthy than F1@0.5 here because of domain shift;
`pred_fraud_rate` shows how the 0.5 threshold misbehaves.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import evaluate, save_results
from src.models.baseline_audio_v2 import mfcc_features

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def norm_ar(s: str) -> str:
    s = _DIACRITICS.sub("", str(s))
    return re.sub("[إأآ]", "ا", s).replace("ى", "ي")


def load_aslc(root: Path, text_col: str | None) -> pd.DataFrame:
    t = pd.read_excel(root / "audio" / "dataset_with_audio.xlsx")
    print("ASLC columns:", list(t.columns))
    if "audio_path" not in t.columns:  # fall back to the slim index
        meta = pd.read_csv(root / "audio" / "audio_metadata.csv")
        t = t.merge(meta[["conversation_id", "audio_path"]], on="conversation_id", how="inner")
    files = {p.name: p for p in (root / "audio").rglob("*.wav")}
    t["wav"] = t["audio_path"].apply(lambda p: files.get(Path(str(p)).name))
    print("unresolved wav:", int(t["wav"].isna().sum()), "of", len(t))
    t = t.dropna(subset=["wav"]).reset_index(drop=True)

    t["y"] = t["label"].astype(str).str.lower().eq("scam").astype(int)
    dcol = next((c for c in t.columns if c.lower() == "dialect"), None)
    t["dialect"] = t[dcol].astype(str) if dcol else "all"

    if text_col is None:
        skip = {"label", "category", "dialect", "audio_path", "wav"}
        obj = [c for c in t.columns if pd.api.types.is_string_dtype(t[c]) and c not in skip]
        pref = [c for c in obj if any(k in c.lower() for k in ("full", "dialog", "conversation", "transcript", "text"))
                and "turn" not in c.lower()] or obj
        text_col = max(pref, key=lambda c: t[c].astype(str).str.len().mean())
    print(f"text column used: '{text_col}'  (override with --text-col)")
    t["text"] = t[text_col].astype(str).map(norm_ar)
    print(t.groupby(["label", "dialect"]).size().unstack(fill_value=0))
    return t


def text_model() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(C=10, max_iter=3000))])


def audio_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000))


def report(name: str, y, score, dialect) -> None:
    res = evaluate(y, score, dialect)
    res["pred_fraud_rate"] = round(float((np.asarray(score) >= 0.5).mean()), 3)
    res["true_fraud_rate"] = round(float(np.mean(y)), 3)
    print(f"\n[{name}] {res}")
    for d in sorted(set(dialect)):
        k = np.asarray(dialect) == d
        if len(set(np.asarray(y)[k])) == 2:
            print(f"   AUC {d:<10} n={k.sum():<4} {roc_auc_score(np.asarray(y)[k], np.asarray(score)[k]):.3f}")
    save_results(name, "aslc", res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vishguard-root", default="data/vishguard")
    ap.add_argument("--aslc-root", default="data/arabic_scam")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--telephony", action="store_true")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--crop-seconds", type=float, default=None, help="audio length control (first N seconds)")
    ap.add_argument("--max-words", type=int, default=None, help="text length control (first N words)")
    args = ap.parse_args()
    tag = ("tel" if args.telephony else "clean") + (f"_c{args.crop_seconds:g}" if args.crop_seconds else "")
    wtag = f"_w{args.max_words}" if args.max_words else ""
    cut = (lambda s: " ".join(str(s).split()[: args.max_words])) if args.max_words else (lambda s: s)

    # ---- ASLC (target domain)
    aslc = load_aslc(Path(args.aslc_root), args.text_col)
    aslc["text"] = aslc["text"].map(cut)
    cache = Path(f"artifacts/features/aslc_mfcc_{tag}.npz")
    if cache.exists() and len(np.load(cache)["X"]) == len(aslc):
        Xa = np.load(cache)["X"]
    else:
        Xa = np.stack(Parallel(n_jobs=-1)(delayed(mfcc_features)(str(p), args.telephony, args.crop_seconds) for p in aslc["wav"]))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=Xa)

    # ---- VISHGUARD (source domain): train + val, no test peeking
    root = Path(args.vishguard_root)
    vg = pd.DataFrame(json.loads((root / "annotations_with_audio.json").read_text(encoding="utf-8")))
    vg["y"] = (vg["type"] == "fraudulent").astype(int)
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    vg = vg[vg["id"].isin(set(sp["train"]) | set(sp["val"]))].reset_index(drop=True)

    # audio: features from the baseline cache if available, else recompute
    ids = list(vg["id"])
    Xv = np.stack(Parallel(n_jobs=-1)(delayed(mfcc_features)(str(root / "audio" / f"{i}.wav"), args.telephony, args.crop_seconds) for i in ids))
    am = audio_model().fit(Xv, vg["y"])
    report(f"xcorpus_audio_mfcc_{tag}", aslc["y"], am.predict_proba(Xa)[:, 1], aslc["dialect"])

    # text: Arabic scripts only (ASLC is Arabic); same normalisation on both sides
    ar = vg[vg["language"] == "ar"]
    tm = text_model().fit(ar["script"].map(cut).map(norm_ar), ar["y"])
    report(f"xcorpus_text_tfidf_ar{wtag}", aslc["y"], tm.predict_proba(aslc["text"])[:, 1], aslc["dialect"])

    if args.cv:  # in-domain upper bound
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        s = cross_val_predict(audio_model(), Xa, aslc["y"], cv=skf, method="predict_proba")[:, 1]
        report(f"indomain_audio_mfcc_{tag}", aslc["y"], s, aslc["dialect"])
        s = cross_val_predict(text_model(), aslc["text"], aslc["y"], cv=skf, method="predict_proba")[:, 1]
        report(f"indomain_text_tfidf{wtag}", aslc["y"], s, aslc["dialect"])


if __name__ == "__main__":
    main()