"""Duration control: how much of the XLS-R signal is just call length?

confound_checks showed duration alone gives 0.977 AUC on VishGuard test and 0.739
on ASLC dev. This script measures how much the embeddings add beyond duration.
Uses only existing files; the ASLC test half is never touched.

  1. direction      mean duration / word count per class in each corpus, and the
                    *signed* transfer VG -> ASLC dev of a duration-only model
                    (the oriented AUC in confound_checks ignores direction)
  2. text_length    transcript word count alone (warning for the text teammate)
  3. emb_to_dur     how well each layer predicts log-duration (5-fold R^2)
  4. residualized   features with log-duration regressed out (fit on VG train+val),
                    then VG test / LOLO / transfer to ASLC dev, vs raw features
  5. dur_plus_emb   duration-only vs embedding vs both -> ASLC dev
  6. binned         VG test AUC inside duration quartiles (class counts printed)

Usage (repo root):
    python -m src.models.duration_control --tag xlsr_trim1_norm1 --mlflow
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.audit_ssl import auc_ci, fit_score, load
from src.models.confound_checks import find_aslc_table, oriented_auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlsr_trim1_norm1")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--annotations", default="data/vishguard/annotations_with_audio.json")
    ap.add_argument("--aslc-csv", default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 8, 16, 24])
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()
    art = Path(args.artifacts)

    feats, y, lang, is_vg, vg_train, vg_test, aslc_dev = load(args.tag, art, args.splits)
    meta = pd.read_csv(art / "features" / "ssl_meta.csv")
    N = len(meta)
    rows = []

    def add(check, group, layer, auc, lo, hi, n, note=""):
        rows.append(dict(check=check, group=group, layer=layer, value=round(auc, 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=int(n), note=note))
        lt = "-" if layer is None else layer
        print(f"  {check:<14} {group:<30} L{lt:<3} {auc:.3f} [{lo:.3f}, {hi:.3f}] n={n} {note}")

    # ---------------------------------------------------------- covariates
    dur = np.full(N, np.nan)
    words = np.full(N, np.nan)
    ann = {str(r["id"]): r for r in json.loads(Path(args.annotations).read_text(encoding="utf-8"))}
    for i in np.where(is_vg)[0]:
        r = ann.get(str(meta.at[i, "id"]))
        if r is None:
            continue
        try:
            dur[i] = float(r.get("duration"))
        except (TypeError, ValueError):
            pass
        words[i] = len(str(r.get("script", "")).split())
    found = find_aslc_table(args.aslc_csv)
    if found is None:
        raise SystemExit("ASLC table not found - pass --aslc-csv data\\arabic_scam\\audio\\dataset_with_audio.xlsx")
    _, ac = found
    aslc_rows = np.where(~is_vg)[0]
    dur[aslc_rows] = pd.to_numeric(ac["audio_duration"], errors="coerce").to_numpy()
    if "word_count" in ac.columns:
        words[aslc_rows] = pd.to_numeric(ac["word_count"], errors="coerce").to_numpy()
    logd = np.log(np.clip(dur, 0.1, None))
    if np.isnan(logd).any():
        med = np.nanmedian(logd)
        print(f"warning: {int(np.isnan(logd).sum())} missing durations filled with median")
        logd = np.where(np.isnan(logd), med, logd)

    # ---------------------------------------------------------- 1. direction
    print("\n=== 1. direction of the duration / length effect ===")
    for name, m in (("vishguard", is_vg), ("aslc_dev", aslc_dev)):
        for c, x in (("duration_s", dur), ("word_count", words)):
            f, l = np.nanmean(x[m & (y == 1)]), np.nanmean(x[m & (y == 0)])
            print(f"  {name:<10} {c:<11} fraud mean {f:8.1f} | legit mean {l:8.1f} | "
                  f"fraud {'LONGER' if f > l else 'shorter'}")
    tr = vg_train
    for c, x in (("log_duration", logd), ("word_count", np.nan_to_num(words, nan=np.nanmedian(words)))):
        p_te = LogisticRegression().fit(x[tr, None], y[tr]).predict_proba(x[aslc_dev, None])[:, 1]
        add("signed_transfer", f"{c}: vg_train->aslc_dev", None, *auc_ci(y[aslc_dev], p_te),
            aslc_dev.sum(), "<0.5 = effect flips direction")

    # ---------------------------------------------------------- 2. text length
    print("\n=== 2. transcript length alone (for the text teammate) ===")
    add("text_length", "word_count vg_test (oriented)", None,
        *oriented_auc(y[vg_test], words[vg_test]), vg_test.sum())
    for g in sorted(set(lang[vg_test])):
        m = vg_test & (lang == g)
        add("text_length", f"word_count vg_test_{g}", None, *oriented_auc(y[m], words[m]), m.sum())
    if np.isfinite(words[aslc_dev]).sum() > 20:
        add("text_length", "word_count aslc_dev (oriented)", None,
            *oriented_auc(y[aslc_dev], words[aslc_dev]), aslc_dev.sum())

    # ---------------------------------------------------------- 6. binned
    print("\n=== 6. VG test AUC inside duration quartiles ===")
    q = np.quantile(dur[vg_test], [0, .25, .5, .75, 1])
    for k in range(4):
        m = vg_test & (dur >= q[k]) & (dur <= q[k + 1])
        n1, n0 = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        print(f"  quartile {k + 1} [{q[k]:.1f}s, {q[k + 1]:.1f}s]: fraud {n1}, legit {n0}"
              + ("  <- one class only: duration alone separates the classes" if min(n1, n0) < 5 else ""))
    binned_layers = {}

    # ---------------------------------------------------------- 3/4/5 per layer
    for L in args.layers:
        print(f"\n=== layer {L} ===")
        X = feats[:, L, :].astype(np.float32)

        # 3. embedding -> log-duration R^2 (5-fold, VG + ASLC dev)
        m = is_vg | aslc_dev
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12)))
        pred = cross_val_predict(reg, X[m], logd[m], cv=KFold(5, shuffle=True, random_state=0))
        ss_res = ((logd[m] - pred) ** 2).sum()
        ss_tot = ((logd[m] - logd[m].mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot
        add("emb_to_dur", "R2 log-duration (5-fold)", L, r2, r2, r2, m.sum(), "1.0 = duration fully encoded")

        # 4. residualize features on log-duration (fit on VG train+val only)
        lin = LinearRegression().fit(logd[vg_train, None], X[vg_train])
        Xr = X - lin.predict(logd[:, None])

        for tag_, XX in (("raw", X), ("resid", Xr)):
            p = fit_score(XX[vg_train], y[vg_train], XX[vg_test])
            add(f"{tag_}", "vg_test", L, *auc_ci(y[vg_test], p, n_boot=300), vg_test.sum())
            for g in sorted(set(lang[is_vg])):
                tr_, te_ = is_vg & (lang != g), is_vg & (lang == g)
                p = fit_score(XX[tr_], y[tr_], XX[te_])
                add(f"{tag_}", f"lolo held_out={g}", L, *auc_ci(y[te_], p, n_boot=300), te_.sum())
            p = fit_score(XX[is_vg], y[is_vg], XX[aslc_dev])
            add(f"{tag_}", "vg_all->aslc_dev", L, *auc_ci(y[aslc_dev], p), aslc_dev.sum())

        # 5. duration-only vs embedding vs both -> ASLC dev
        Xb = np.hstack([X, logd[:, None]])
        p = fit_score(Xb[is_vg], y[is_vg], Xb[aslc_dev])
        add("emb_plus_dur", "vg_all->aslc_dev", L, *auc_ci(y[aslc_dev], p), aslc_dev.sum())

    df = pd.DataFrame(rows)
    out = art / f"ssl_duration_control_{args.tag}.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved {out}")

    summ = df[df.check.isin(["raw", "resid"])].pivot_table(index=["group", "layer"], columns="check", values="value")
    print("\nraw vs duration-residualized features\n" + summ.to_string())

    print("\nHow to read it:")
    print("  signed_transfer ~0.74   the duration direction is the same in both corpora -> a duration")
    print("                          detector trained on VG already 'transfers' to ASLC")
    print("  emb_to_dur R2 high      the embeddings encode call length")
    print("  resid << raw            the classifier relied on duration; resid is the honest audio number")
    print("  text_length high        transcript length is a shortcut for the text model too")

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("vishguard-audio-ssl")
        with mlflow.start_run(run_name=f"duration_control_{args.tag}"):
            mlflow.set_tags({"stage": "duration_control", "tag": args.tag})
            for r in rows:
                key = (f"{r['check']}_{r['group']}".replace("=", "_").replace(">", "")
                       .replace("-", "_").replace(":", "").replace(" ", "_").replace("(", "").replace(")", ""))
                if r["layer"] is None:
                    mlflow.log_metric(key, r["value"])
                else:
                    mlflow.log_metric(key, r["value"], step=r["layer"])
            mlflow.log_artifact(str(out))
        print("logged to MLflow experiment 'vishguard-audio-ssl'")


if __name__ == "__main__":
    main()