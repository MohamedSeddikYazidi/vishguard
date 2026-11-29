"""Follow-up to audit_ssl: is the audio signal a shortcut (duration / speaking rate),
and where does the Arabic transfer come from?

Uses only existing files - no re-extraction. ASLC test half is never used.

  1. trivial features   AUC of duration and words/sec alone (VG test, per language,
                        ASLC dev). If ~0.9+, the "audio" signal is mostly length/speed.
  2. lolo_all_layers    Leave-One-Language-Out on every layer (explains the layer-16
                        held_out=ar = 0.53 anomaly)
  3. subset_transfer    train on VG-AR only vs VG-EN+FR only -> ASLC dev, every layer
  4. aslc_dialect_cv    within-ASLC-dev AUC with leave-one-dialect-out CV (is the 0.98
                        within-ASLC score a real cue or a recording/speaker artifact?)

Usage (repo root):
    python -m src.models.confound_checks --tag xlsr_trim1_norm1 --mlflow
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from src.models.audit_ssl import auc_ci, clf, fit_score, load


def oriented_auc(y, x):
    """AUC of a single feature, direction-free (max of AUC, 1-AUC), with CI."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    y, x = np.asarray(y)[ok], x[ok]
    a = roc_auc_score(y, x)
    sign = 1 if a >= 0.5 else -1
    return auc_ci(y, sign * x)


SKIP_DIRS = {".venv", "venv", ".git", "mlruns", "node_modules", "__pycache__", ".dvc"}


def read_table(p: Path) -> pd.DataFrame | None:
    try:
        suf = p.suffix.lower()
        if suf == ".csv":
            return pd.read_csv(p)
        if suf == ".parquet":
            return pd.read_parquet(p)
        if suf in (".xlsx", ".xls"):
            return pd.read_excel(p)
        if suf == ".jsonl":
            return pd.read_json(p, lines=True)
        if suf == ".json":
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):  # e.g. {"data": [...]}
                d = next((v for v in d.values() if isinstance(v, list)), None)
            if isinstance(d, list) and d and isinstance(d[0], dict):
                return pd.DataFrame(d)
    except Exception:
        return None
    return None


def find_aslc_table(explicit: str | None) -> tuple[Path, pd.DataFrame] | None:
    if explicit:
        df = read_table(Path(explicit))
        if df is None:
            raise SystemExit(f"could not read {explicit}")
        return Path(explicit), df
    for p in Path(".").rglob("*"):
        if (p.suffix.lower() not in (".csv", ".json", ".jsonl", ".parquet", ".xlsx", ".xls")
                or SKIP_DIRS & set(p.parts) or not p.is_file()
                or p.stat().st_size > 200_000_000):
            continue
        df = read_table(p)
        if df is not None and "audio_duration" in df.columns and \
                ("full_conversation" in df.columns or "label_binary" in df.columns):
            return p, df
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlsr_trim1_norm1")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--annotations", default="data/vishguard/annotations_with_audio.json")
    ap.add_argument("--aslc-csv", default=None)
    ap.add_argument("--dialect-layers", type=int, nargs="+", default=[0, 8, 16, 24])
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()
    art = Path(args.artifacts)

    feats, y, lang, is_vg, vg_train, vg_test, aslc_dev = load(args.tag, art, args.splits)
    meta = pd.read_csv(art / "features" / "ssl_meta.csv")
    n_layers = feats.shape[1]
    rows = []

    def add(check, group, layer, auc, lo, hi, n):
        rows.append(dict(check=check, group=group, layer=layer, auc=round(auc, 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=int(n)))
        print(f"  {check:<18} {group:<22} L{layer if layer is not None else '-':<3} "
              f"AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] n={n}")

    # ------------------------------------------------ 1. trivial features
    print("\n=== 1. duration / speaking-rate alone ===")
    dur = np.full(len(meta), np.nan)
    wps = np.full(len(meta), np.nan)

    ann = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    ann = {str(r["id"]): r for r in ann}
    for i in np.where(is_vg)[0]:
        r = ann.get(str(meta.at[i, "id"]))
        if r is None:
            continue
        try:
            dur[i] = float(r.get("duration"))
            wps[i] = len(str(r.get("script", "")).split()) / dur[i]
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    found = find_aslc_table(args.aslc_csv)
    aslc_rows = np.where(~is_vg)[0]
    if found is None:
        print("warning: ASLC table with 'audio_duration' not found anywhere in the repo - "
              "skipping ASLC trivial features (pass --aslc-csv to include them)")
        aslc_csv, ac = None, pd.DataFrame()
    else:
        aslc_csv, ac = found
    if found is None:
        pass
    elif len(ac) != len(aslc_rows):
        print(f"warning: {aslc_csv} has {len(ac)} rows, meta has {len(aslc_rows)} ASLC rows - "
              "skipping ASLC trivial features")
    else:
        lab_col = "label_binary" if "label_binary" in ac.columns else None
        if lab_col is not None:
            agree = (ac[lab_col].astype(int).to_numpy() == y[aslc_rows]).mean()
            print(f"ASLC csv: {aslc_csv} | label agreement with ssl_meta: {agree:.1%}")
            if agree < 0.99:
                print("warning: row order may differ from ssl_meta - ASLC trivial features unreliable")
        dur[aslc_rows] = pd.to_numeric(ac["audio_duration"], errors="coerce").to_numpy()
        if "word_count" in ac.columns:
            wps[aslc_rows] = pd.to_numeric(ac["word_count"], errors="coerce").to_numpy() / dur[aslc_rows]

    for name, x in (("duration", dur), ("words_per_sec", wps)):
        add(f"trivial_{name}", "vg_test", None, *oriented_auc(y[vg_test], x[vg_test]), vg_test.sum())
        for g in sorted(set(lang[vg_test])):
            m = vg_test & (lang == g)
            add(f"trivial_{name}", f"vg_test_{g}", None, *oriented_auc(y[m], x[m]), m.sum())
        if np.isfinite(x[aslc_dev]).sum() > 20:
            add(f"trivial_{name}", "aslc_dev", None, *oriented_auc(y[aslc_dev], x[aslc_dev]), aslc_dev.sum())

    # ------------------------------------------- 2 + 3. every layer
    print("\n=== 2. LOLO + 3. subset transfer, all layers ===")
    langs = sorted(set(lang[is_vg]))
    for L in range(n_layers):
        X = feats[:, L, :].astype(np.float32)
        for g in langs:
            tr, te = is_vg & (lang != g), is_vg & (lang == g)
            add("lolo", f"held_out={g}", L, *auc_ci(y[te], fit_score(X[tr], y[tr], X[te]), n_boot=300), te.sum())
        for name, tr in (("vg_ar_only", is_vg & (lang == "ar")),
                         ("vg_en_fr_only", is_vg & np.isin(lang, ["en", "fr"]))):
            add("subset_transfer", f"{name}->aslc_dev", L,
                *auc_ci(y[aslc_dev], fit_score(X[tr], y[tr], X[aslc_dev]), n_boot=300), aslc_dev.sum())

    # ------------------------------------------- 4. leave-one-dialect-out in ASLC dev
    print("\n=== 4. within-ASLC dev, leave-one-dialect-out ===")
    dial = meta["dialect"].astype(str).to_numpy()
    idx = np.where(aslc_dev)[0]
    for L in args.dialect_layers:
        X = feats[idx, L, :].astype(np.float32)
        p = cross_val_predict(clf(), X, y[idx], groups=dial[idx], cv=LeaveOneGroupOut(),
                              method="predict_proba")[:, 1]
        add("aslc_dialect_cv", "leave_one_dialect_out", L, *auc_ci(y[idx], p), len(idx))

    df = pd.DataFrame(rows)
    out = art / f"ssl_confounds_{args.tag}.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved {out}")

    # compact summary tables for the all-layer checks
    for check in ("lolo", "subset_transfer"):
        piv = df[df.check == check].pivot(index="layer", columns="group", values="auc")
        print(f"\n{check} (AUC by layer)\n{piv.to_string()}")

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("vishguard-audio-ssl")
        with mlflow.start_run(run_name=f"confounds_{args.tag}"):
            mlflow.set_tags({"stage": "confound_checks", "tag": args.tag})
            for r in rows:
                key = f"{r['check']}_{r['group']}".replace("=", "_").replace(">", "").replace("-", "_")
                if r["layer"] is None:
                    mlflow.log_metric(key, r["auc"])
                else:
                    mlflow.log_metric(key, r["auc"], step=r["layer"])
            mlflow.log_artifact(str(out))
        print("logged to MLflow experiment 'vishguard-audio-ssl'")


if __name__ == "__main__":
    main()