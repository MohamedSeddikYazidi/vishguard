"""Synthetic-bias audit on saved SSL embeddings (VishGuard, Member 2 - audio).

Runs only on the existing artifacts/features/ssl_<tag>.npz - no re-extraction.
The ASLC *test* half is never used here (only the dev half), so the final
held-out evaluation stays clean.

Checks, for a few layers (default 0 8 16 24):
  1. per_language   VishGuard test AUC per language (EN / FR / AR)
  2. lolo           Leave-One-Language-Out: train on 2 VG languages, test on the 3rd
  3. shuffled       sanity: train with shuffled labels -> test AUC should be ~0.5
  4. dataset_id     can a classifier tell VishGuard from ASLC (dev)? (CV AUC)
  5. language_id    can it tell the VG languages apart? (CV accuracy)
  6. aslc_within    5-fold CV fraud AUC inside ASLC dev only (reference ceiling
                    for real audio) vs transfer AUC VG -> ASLC dev

Usage (repo root):
    python -m src.models.audit_ssl --tag xlsr_trim1_norm1
    python -m src.models.audit_ssl --tag xlsr_trim1_norm1 --layers 0 4 8 12 16 20 24 --mlflow
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_VG = 3059  # fallback only: extraction order is VishGuard first, then ASLC
NEG = {"0", "legitimate", "legit", "not_scam", "notscam", "normal", "benign",
       "non_fraud", "not_fraud", "nonfraud", "ham", "false"}
POS = {"1", "fraud", "fraudulent", "scam", "vishing", "phishing", "spam", "true"}


# --------------------------------------------------------------------- helpers
def pick(df: pd.DataFrame, names: list[str], required: bool = True) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    if required:
        raise SystemExit(f"ssl_meta.csv: none of {names} found. Columns: {list(df.columns)}")
    return None


def to_binary(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int).to_numpy()
    out = []
    for v in s.astype(str).str.strip().str.lower():
        if v in NEG:
            out.append(0)
        elif v in POS:
            out.append(1)
        else:
            raise SystemExit(f"unknown label value '{v}' - add it to NEG/POS in audit_ssl.py")
    return np.array(out)


def clf() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def auc_ci(y, p, n_boot=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return float(roc_auc_score(y, p)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_score(Xtr, ytr, Xte):
    m = clf().fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def cv_auc(X, y, seed=0):
    p = cross_val_predict(clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return auc_ci(y, p)


# ------------------------------------------------------------------ data load
def load(tag: str, art: Path, splits_path: str = "src/data/splits.json"):
    feats_path = art / "features" / f"ssl_{tag}.npz"
    if not feats_path.exists():
        raise SystemExit(f"missing {feats_path}")
    z = np.load(feats_path, allow_pickle=True)
    feats = z["feats"]
    meta = pd.read_csv(art / "features" / "ssl_meta.csv")
    if len(meta) != len(feats):
        raise SystemExit(f"ssl_meta.csv has {len(meta)} rows but feats has {len(feats)}")
    print("meta columns:", list(meta.columns))

    # source
    src_col = pick(meta, ["source", "dataset", "corpus", "domain", "src"], required=False)
    if src_col:
        src = meta[src_col].astype(str).str.lower()
        is_aslc = src.str.contains("aslc|arabic_scam|arabic").to_numpy()
    else:
        print(f"warning: no source column - assuming first {N_VG} rows are VishGuard")
        is_aslc = np.arange(len(meta)) >= N_VG
    is_vg = ~is_aslc

    y = to_binary(meta[pick(meta, ["label_binary", "label", "y", "target", "is_fraud", "fraud"])])

    # VG language: 'language' if present, else 'dialect' (en/fr/ar for VG rows;
    # ASLC rows hold Arabic dialects but lang is only ever used on VG rows)
    lang_col = pick(meta, ["language", "lang", "dialect"], required=False)
    lang = meta[lang_col].astype(str).str.lower().to_numpy() if lang_col else None

    split_col = pick(meta, ["split", "subset", "fold"], required=False)
    if split_col:
        split = meta[split_col].astype(str).str.lower().to_numpy()
    else:
        split_file_vg = next((p for p in [Path(splits_path)] if p.exists()), None)
        if split_file_vg is None:
            raise SystemExit(f"no split column in ssl_meta.csv and {splits_path} not found (use --splits)")
        sj = json.loads(split_file_vg.read_text(encoding="utf-8"))
        id_to_split = {str(i): k for k in ("train", "val", "test") for i in sj.get(k, [])}
        ids = meta[pick(meta, ["id", "file_id", "uid"])].astype(str)
        split = np.array([id_to_split.get(i, "none") if v else "aslc"
                          for i, v in zip(ids, is_vg)])
        n_missing = int(((split == "none") & is_vg).sum())
        print(f"split from {split_file_vg}: " +
              ", ".join(f"{k} {int(((split == k) & is_vg).sum())}" for k in ("train", "val", "test")) +
              f" | VG ids not in splits.json: {n_missing}")
    vg_test = is_vg & (split == "test")
    vg_train = is_vg & np.isin(split, ["train", "val", "valid", "validation", "dev"])

    # ASLC dev half
    aslc_idx = np.where(is_aslc)[0]
    aslc_dev = np.zeros(len(meta), bool)
    split_file = art / "aslc_dev_test.json"
    if split_file.exists():
        js = json.loads(split_file.read_text(encoding="utf-8"))
        dev = js.get("dev") or js.get("aslc_dev") or js.get("dev_idx") or js.get("dev_ids")
        if dev is None:
            raise SystemExit(f"{split_file}: no 'dev' key. Keys: {list(js)}")
        if all(isinstance(v, (int, np.integer)) for v in dev):
            dev = np.asarray(dev)
            if dev.max() < len(aslc_idx):            # local ASLC indices
                aslc_dev[aslc_idx[dev]] = True
            else:                                     # global row indices
                aslc_dev[dev] = True
        else:
            id_col = pick(meta, ["id", "file_id", "conversation_id", "uid", "name", "audio_path", "path"])
            ids = meta[id_col].astype(str)
            aslc_dev = is_aslc & ids.isin([str(v) for v in dev]).to_numpy()
    else:
        aslc_split = np.isin(split, ["dev", "aslc_dev"]) & is_aslc
        if aslc_split.any():
            aslc_dev = aslc_split
        else:
            raise SystemExit("no artifacts/aslc_dev_test.json - run ssl_embeddings eval first")
    print(f"VG train+val {vg_train.sum()} | VG test {vg_test.sum()} | ASLC dev {aslc_dev.sum()} "
          f"(ASLC test not used)")
    if aslc_dev.sum() == 0 or vg_test.sum() == 0:
        raise SystemExit("empty split - check the split columns printed above")
    return feats, y, lang, is_vg, vg_train, vg_test, aslc_dev


# ----------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlsr_trim1_norm1")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 8, 16, 24])
    ap.add_argument("--mlflow", action="store_true", help="log results to MLflow")
    args = ap.parse_args()
    art = Path(args.artifacts)

    feats, y, lang, is_vg, vg_train, vg_test, aslc_dev = load(args.tag, art, args.splits)
    rows = []

    def add(layer, check, group, auc, lo, hi, n, note=""):
        rows.append(dict(layer=layer, check=check, group=group, auc=round(auc, 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=int(n), note=note))

    for L in args.layers:
        print(f"\n=== layer {L} ===")
        X = feats[:, L, :].astype(np.float32)

        # 1. per-language AUC on VG test
        p_test = fit_score(X[vg_train], y[vg_train], X[vg_test])
        add(L, "vg_test", "all", *auc_ci(y[vg_test], p_test), vg_test.sum())
        if lang is not None:
            lt = lang[vg_test]
            for g in sorted(set(lt)):
                m = lt == g
                add(L, "per_language", g, *auc_ci(y[vg_test][m], p_test[m]), m.sum())

        # 2. LOLO
        if lang is not None:
            for g in sorted(set(lang[is_vg])):
                tr = is_vg & (lang != g)
                te = is_vg & (lang == g)
                p = fit_score(X[tr], y[tr], X[te])
                add(L, "lolo", f"held_out={g}", *auc_ci(y[te], p), te.sum())

        # 3. shuffled-label sanity
        rng = np.random.default_rng(0)
        y_sh = rng.permutation(y[vg_train])
        p = fit_score(X[vg_train], y_sh, X[vg_test])
        add(L, "shuffled_labels", "vg_test", *auc_ci(y[vg_test], p), vg_test.sum(), "expect ~0.5")

        # 4. dataset id: VG (sample same size as ASLC dev, balanced) vs ASLC dev
        vg_rows = np.where(is_vg)[0]
        vg_s = rng.choice(vg_rows, size=min(len(vg_rows), aslc_dev.sum()), replace=False)
        idx = np.concatenate([vg_s, np.where(aslc_dev)[0]])
        d = np.r_[np.zeros(len(vg_s), int), np.ones(aslc_dev.sum(), int)]
        add(L, "dataset_id", "vg_vs_aslc_dev", *cv_auc(X[idx], d), len(idx), "1.0 = sources trivially separable")

        # 5. language id inside VG (macro one-vs-rest accuracy via CV)
        if lang is not None:
            m = clf()
            pred = cross_val_predict(m, X[is_vg], lang[is_vg], cv=StratifiedKFold(5, shuffle=True, random_state=0))
            acc = float((pred == lang[is_vg]).mean())
            add(L, "language_id_acc", "vg", acc, acc, acc, is_vg.sum(), "accuracy, not AUC")

        # 6. transfer vs within-ASLC ceiling
        tr_all = is_vg  # all VishGuard -> ASLC dev
        p = fit_score(X[tr_all], y[tr_all], X[aslc_dev])
        add(L, "transfer", "vg_all->aslc_dev", *auc_ci(y[aslc_dev], p), aslc_dev.sum())
        add(L, "aslc_within_cv", "aslc_dev_5fold", *cv_auc(X[aslc_dev], y[aslc_dev]), aslc_dev.sum(),
            "ceiling: real audio trained on real audio")

        for r in rows:
            if r["layer"] == L:
                print(f"  {r['check']:<16} {r['group']:<18} AUC {r['auc']:.3f} "
                      f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] n={r['n']} {r['note']}")

    df = pd.DataFrame(rows)
    out_csv = art / f"ssl_audit_{args.tag}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv}")

    print("\nHow to read it:")
    print("  shuffled ~0.5            pipeline has no leakage")
    print("  lolo ~1.0 at layer 0     fraud/legit differ acoustically regardless of language -> TTS/pipeline shortcut likely")
    print("  dataset_id ~1.0          embeddings encode the source strongly; transfer AUC must be read with that in mind")
    print("  transfer vs aslc_within  if close, VG training already reaches what real audio alone gives")

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("vishguard-audio-ssl")
        with mlflow.start_run(run_name=f"audit_{args.tag}"):
            mlflow.set_tags({"stage": "bias_audit", "tag": args.tag})
            mlflow.log_param("layers", " ".join(map(str, args.layers)))
            for r in rows:
                key = f"{r['check']}_{r['group']}".replace("=", "_").replace(">", "").replace("-", "_")
                mlflow.log_metric(key, r["auc"], step=r["layer"])
            mlflow.log_artifact(str(out_csv))
        print("logged to MLflow experiment 'vishguard-audio-ssl'")


if __name__ == "__main__":
    main()