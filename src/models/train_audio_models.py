"""Train the final audio models (Member 2) on saved XLS-R features and export them.

Models
  duration   logistic regression on log call duration (the baseline every model must beat)
  lr_L<k>    standardised logistic regression on one XLS-R layer (default 16)
  wmlp       learned softmax weights over all 25 layers -> 2048 -> 256 -> 1 MLP,
             ensemble of --seeds seeds

Protocol
  - train on VishGuard train, early-stop / pick the decision threshold on VishGuard val
  - report VishGuard test (all + per language), ASLC dev, and ASLC test (with bootstrap CI)
  - out-of-fold probabilities for VishGuard train+val (5 folds) so the fusion team can
    stack them without leakage; plain predictions for VG test and ASLC
  - everything logged to MLflow (experiment vishguard-audio-models)

Usage (repo root, after `python -m src.models.export_audio_features`):
    python -m src.models.train_audio_models                                # crop8x1 features
    python -m src.models.train_audio_models --tag xlsr_trim1_norm1 --name full   # full-call features

Outputs
    models/audio/<name>/  lr_L16.joblib, duration.joblib, wmlp_seed<k>.pt, wmlp_norm.npz, config.json
    artifacts/fusion/audio_preds_<name>.csv   id, corpus, split, y, p_duration, p_lr, p_wmlp
    artifacts/audio_models_<name>.json        all metrics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------- metrics
def auc_ci(y, p, n_boot=2000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def best_f1_threshold(y, p):
    grid = np.unique(np.round(p, 4))
    if len(grid) > 400:
        grid = np.quantile(p, np.linspace(0.01, 0.99, 400))
    f1s = [f1_score(y, p >= t, average="macro") for t in grid]
    return float(grid[int(np.argmax(f1s))])


def report(y, p, thr, ci=False):
    pred = (p >= thr).astype(int)
    out = {"auc": round(float(roc_auc_score(y, p)), 4),
           "pr_auc": round(float(average_precision_score(y, p)), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
           "pred_fraud_rate": round(float(pred.mean()), 3),
           "true_fraud_rate": round(float(np.mean(y)), 3),
           "confusion_tn_fp_fn_tp": confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()}
    if ci:
        out["auc_ci95"] = auc_ci(y, p)
    return out


# ----------------------------------------------------------------- weighted-layer MLP
def build_wmlp(n_layers, dim, hidden=256, dropout=0.3):
    import torch
    import torch.nn as nn

    class WMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_logits = nn.Parameter(torch.zeros(n_layers))
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):                       # x: (B, L, D), already standardised
            w = torch.softmax(self.layer_logits, 0)
            return self.head((x * w[None, :, None]).sum(1)).squeeze(-1)

        def embed(self, x):                         # 256-d vector for fusion
            w = torch.softmax(self.layer_logits, 0)
            return self.head[:3]((x * w[None, :, None]).sum(1))

    return WMLP()


def train_wmlp(Xtr, ytr, Xva, yva, mu, sd, seed, device, epochs=40, lr=1e-3, wd=1e-2, bs=64, patience=8):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_wmlp(Xtr.shape[1], Xtr.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    mu_t, sd_t = torch.tensor(mu, device=device), torch.tensor(sd, device=device)

    def batches(X, idx):
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            yield b, (torch.tensor(X[b].astype(np.float32), device=device) - mu_t) / sd_t

    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for b, xb in batches(Xtr, np.random.permutation(len(Xtr))):
            opt.zero_grad()
            loss = lossf(model(xb), torch.tensor(ytr[b], dtype=torch.float32, device=device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(xb) for _, xb in batches(Xva, np.arange(len(Xva)))])
            vl = float(lossf(pv, torch.tensor(yva, dtype=torch.float32, device=device)))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_wmlp(model, X, mu, sd, device, bs=256):
    import torch

    mu_t, sd_t = torch.tensor(mu, device=device), torch.tensor(sd, device=device)
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = (torch.tensor(X[s:s + bs].astype(np.float32), device=device) - mu_t) / sd_t
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def layer_stats(X):
    mu = X.astype(np.float32).mean(0)
    sd = X.astype(np.float32).std(0) + 1e-5
    return mu.astype(np.float32), sd.astype(np.float32)


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlsr_trim1_norm1_crop8x1", help="feature file suffix")
    ap.add_argument("--name", default="crop8", help="name of this model set (folder + file names)")
    ap.add_argument("--layer", type=int, default=16, help="layer for the logistic-regression model")
    ap.add_argument("--seeds", type=int, default=3, help="seeds in the MLP ensemble")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-mlp", action="store_true", help="skip the MLP (CPU-only machines)")
    ap.add_argument("--meta", default="artifacts/fusion/audio_meta.csv")
    ap.add_argument("--features", default="artifacts/features")
    ap.add_argument("--models-dir", default="models/audio")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    meta = pd.read_csv(args.meta, dtype={"id": str})
    feats = np.load(Path(args.features) / f"ssl_{args.tag}.npz", allow_pickle=True)["feats"]
    if len(meta) != len(feats):
        raise SystemExit("audio_meta.csv and the features differ in length - rerun export_audio_features")
    y = meta["y"].to_numpy().astype(int)
    sp = meta["split"].to_numpy()
    idx = {k: np.where(sp == k)[0] for k in ("train", "val", "test", "aslc_dev", "aslc_test")}
    trva = np.concatenate([idx["train"], idx["val"]])
    print({k: len(v) for k, v in idx.items()})

    logd = np.log(np.clip(meta["duration_s"].to_numpy(float), 0.1, None))
    logd = np.where(np.isfinite(logd), logd, np.nanmedian(logd))[:, None]
    XL = feats[:, args.layer, :].astype(np.float32)

    out_dir = Path(args.models_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = meta[["id", "corpus", "split", "y"]].copy()
    results = {"tag": args.tag, "layer": args.layer, "seeds": args.seeds, "models": {}}
    skf = StratifiedKFold(5, shuffle=True, random_state=0)

    def sk_model(kind):
        if kind == "duration":
            return LogisticRegression()
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))

    # ---------------- sklearn models: duration + LR on one layer
    for key, kind, X in (("p_duration", "duration", logd), ("p_lr", "lr", XL)):
        p = np.zeros(len(meta))
        for f_tr, f_te in skf.split(trva, y[trva]):            # out-of-fold on train+val
            m = sk_model(kind).fit(X[trva[f_tr]], y[trva[f_tr]])
            p[trva[f_te]] = m.predict_proba(X[trva[f_te]])[:, 1]
        m = sk_model(kind).fit(X[idx["train"]], y[idx["train"]])
        thr = best_f1_threshold(y[idx["val"]], m.predict_proba(X[idx["val"]])[:, 1])
        final = sk_model(kind).fit(X[trva], y[trva])           # deployed model: train+val
        rest = np.concatenate([idx["test"], idx["aslc_dev"], idx["aslc_test"]])
        p[rest] = final.predict_proba(X[rest])[:, 1]
        preds[key] = p
        fname = "duration.joblib" if kind == "duration" else f"lr_L{args.layer}.joblib"
        joblib.dump({"model": final, "threshold": thr, "layer": args.layer, "tag": args.tag}, out_dir / fname)
        results["models"][key] = {"threshold_from_vg_val": round(thr, 4)}

    # ---------------- weighted-layer MLP ensemble
    if not args.no_mlp:
        print("training weighted-layer MLP ...")
        p = np.zeros(len(meta))
        for k, (f_tr, f_te) in enumerate(skf.split(trva, y[trva])):   # out-of-fold, 1 seed per fold
            a, b = trva[f_tr], trva[f_te]
            mu, sd = layer_stats(feats[a])
            inner = np.random.default_rng(k).permutation(len(a))
            n_va = max(50, len(a) // 8)
            mdl = train_wmlp(feats[a[inner[n_va:]]], y[a[inner[n_va:]]], feats[a[inner[:n_va]]],
                             y[a[inner[:n_va]]], mu, sd, seed=k, device=device, epochs=args.epochs)
            p[b] = predict_wmlp(mdl, feats[b], mu, sd, device)
            print(f"  fold {k + 1}/5 done")
        mu, sd = layer_stats(feats[idx["train"]])
        np.savez(out_dir / "wmlp_norm.npz", mu=mu, sd=sd)
        rest = np.concatenate([idx["test"], idx["aslc_dev"], idx["aslc_test"], idx["val"]])
        ens, wts = [], []
        for s in range(args.seeds):
            mdl = train_wmlp(feats[idx["train"]], y[idx["train"]], feats[idx["val"]], y[idx["val"]],
                             mu, sd, seed=100 + s, device=device, epochs=args.epochs)
            torch.save(mdl.state_dict(), out_dir / f"wmlp_seed{s}.pt")
            ens.append(predict_wmlp(mdl, feats[rest], mu, sd, device))
            wts.append(torch.softmax(mdl.layer_logits.detach().cpu(), 0).numpy())
            print(f"  seed {s + 1}/{args.seeds} done")
        pe = np.mean(ens, 0)
        val_pos = np.isin(rest, idx["val"])
        thr = best_f1_threshold(y[rest[val_pos]], pe[val_pos])
        keep = ~val_pos                                        # val keeps its out-of-fold value
        p[rest[keep]] = pe[keep]
        preds["p_wmlp"] = p
        lw = np.mean(wts, 0)
        results["models"]["p_wmlp"] = {"threshold_from_vg_val": round(thr, 4),
                                        "layer_weights": [round(float(v), 4) for v in lw],
                                        "top_layers": np.argsort(lw)[::-1][:5].tolist()}
        print("  learned layer weights, top 5:", results["models"]["p_wmlp"]["top_layers"])

    # ---------------- metrics
    lang = meta["language"].to_numpy()
    rows = []
    for key in [c for c in preds.columns if c.startswith("p_")]:
        thr = results["models"][key]["threshold_from_vg_val"]
        p = preds[key].to_numpy()
        r = results["models"][key]
        r["vg_oof_trainval"] = report(y[trva], p[trva], thr)
        r["vg_test"] = report(y[idx["test"]], p[idx["test"]], thr, ci=True)
        r["vg_test_per_language_auc"] = {g: round(float(roc_auc_score(y[idx["test"]][lang[idx["test"]] == g],
                                                                       p[idx["test"]][lang[idx["test"]] == g])), 4)
                                         for g in sorted(set(lang[idx["test"]]))}
        thr_aslc = best_f1_threshold(y[idx["aslc_dev"]], p[idx["aslc_dev"]])   # threshold re-chosen on ASLC dev
        r["aslc_threshold_from_dev"] = round(thr_aslc, 4)
        r["aslc_dev"] = report(y[idx["aslc_dev"]], p[idx["aslc_dev"]], thr_aslc)
        r["aslc_test"] = report(y[idx["aslc_test"]], p[idx["aslc_test"]], thr_aslc, ci=True)
        rows.append({"model": key, "vg_test_auc": r["vg_test"]["auc"], "vg_test_f1": r["vg_test"]["macro_f1"],
                     "aslc_dev_auc": r["aslc_dev"]["auc"], "aslc_test_auc": r["aslc_test"]["auc"],
                     "aslc_test_ci": r["aslc_test"]["auc_ci95"], "aslc_test_f1": r["aslc_test"]["macro_f1"]})

    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    print("\nAn audio model is only useful if it beats p_duration on ASLC (CI lower bound above p_duration's AUC).")

    Path("artifacts/fusion").mkdir(parents=True, exist_ok=True)
    preds.to_csv(f"artifacts/fusion/audio_preds_{args.name}.csv", index=False)
    Path(f"artifacts/audio_models_{args.name}.json").write_text(json.dumps(results, indent=2))
    (out_dir / "config.json").write_text(json.dumps({"tag": args.tag, "layer": args.layer, "seeds": args.seeds,
                                                     "crop_sec": 8 if "crop8" in args.tag else 0,
                                                     "crop_pos": "start" if args.tag.endswith("_start") else "center"},
                                                    indent=2))
    print(f"\nsaved models in {out_dir}")
    print(f"saved artifacts/fusion/audio_preds_{args.name}.csv (out-of-fold on VG train+val)")
    print(f"saved artifacts/audio_models_{args.name}.json")

    try:
        import mlflow
        mlflow.set_experiment("vishguard-audio-models")
        with mlflow.start_run(run_name=args.name):
            mlflow.log_params({"tag": args.tag, "layer": args.layer, "seeds": args.seeds, "epochs": args.epochs})
            for r in rows:
                for k in ("vg_test_auc", "vg_test_f1", "aslc_dev_auc", "aslc_test_auc", "aslc_test_f1"):
                    mlflow.log_metric(f"{r['model']}_{k}", r[k])
            mlflow.log_artifact(f"artifacts/audio_models_{args.name}.json")
            mlflow.log_artifacts(str(out_dir), artifact_path="models")
        print("logged to MLflow experiment 'vishguard-audio-models'")
    except Exception as e:                      # tracking must never break training
        print("MLflow logging skipped:", e)


if __name__ == "__main__":
    main()
