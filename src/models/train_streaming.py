"""Second-by-second (streaming) audio models: how early can a call be flagged?

Models (trained on VishGuard train, early stopping on VishGuard val)
  cummean_lr  at second t: average of the chunks heard so far -> logistic regression (one per t)
  gru         causal GRU over the chunk sequence, a fraud probability after every second
              (ensemble of --seeds seeds)

Evaluation at t = 1 .. T seconds, ONLY on calls still running at t, so the model can
never see that a call has ended (no duration leak). Reported per t:
  VG test AUC, ASLC dev AUC, plus class counts; ASLC test AUC with bootstrap CI only at
  the declared checkpoints --report-at (default 3 5 10 s), scored once.
  'duration_oracle' = AUC a cheat that knew the final call length would get among the
  calls still running: the length shortcut the streaming models cannot use.

    python -m src.models.train_streaming                       # uses chunks_xlsr_20s.npz
Outputs
    artifacts/streaming_auc_by_second.csv / .png, artifacts/streaming_results.json
    models/audio/streaming/  gru_seed<k>.pt, norm.npz, config.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def auc_ci(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            v.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


# ------------------------------------------------------------------ GRU
def build_gru(d_in, d_proj=256, d_hid=128, dropout=0.3):
    import torch.nn as nn

    class StreamGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_proj), nn.ReLU(), nn.Dropout(dropout))
            self.gru = nn.GRU(d_proj, d_hid, batch_first=True)          # unidirectional = causal
            self.head = nn.Linear(d_hid, 1)

        def forward(self, x, h=None):           # x (B, T, d_in) -> logits (B, T), state
            o, h = self.gru(self.proj(x), h)
            return self.head(o).squeeze(-1), h

    return StreamGRU()


def train_gru(X, M, y, tr, va, mu, sd, seed, device, epochs=60, lr=1e-3, wd=1e-2, bs=64, patience=8):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_gru(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    mu_t, sd_t = torch.tensor(mu, device=device), torch.tensor(sd, device=device)

    def batch(idx):
        xb = (torch.tensor(X[idx].astype(np.float32), device=device) - mu_t) / sd_t
        mb = torch.tensor(M[idx], device=device)
        xb = xb * mb[..., None]                                          # zero after the call ends
        yb = torch.tensor(y[idx], dtype=torch.float32, device=device)[:, None].expand_as(mb)
        return xb, mb, yb

    def masked_loss(logits, mb, yb):
        l = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="none")
        return (l * mb).sum() / mb.sum().clamp(min=1)

    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), bs):
            xb, mb, yb = batch(perm[s:s + bs])
            opt.zero_grad()
            masked_loss(model(xb)[0], mb, yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0.0
            for s in range(0, len(va), 256):
                xb, mb, yb = batch(va[s:s + 256])
                l = torch.nn.functional.binary_cross_entropy_with_logits(model(xb)[0], yb, reduction="none")
                tot += float((l * mb).sum()); cnt += float(mb.sum())
            vl = tot / max(cnt, 1)
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model


def gru_predict(model, X, M, mu, sd, device, bs=256):
    import torch

    mu_t, sd_t = torch.tensor(mu, device=device), torch.tensor(sd, device=device)
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = (torch.tensor(X[s:s + bs].astype(np.float32), device=device) - mu_t) / sd_t
            xb = xb * torch.tensor(M[s:s + bs], device=device)[..., None]
            out.append(torch.sigmoid(model(xb)[0]).cpu().numpy())
    return np.concatenate(out)                                           # (N, T)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="artifacts/features/chunks_xlsr_20s.npz")
    ap.add_argument("--meta", default="artifacts/fusion/audio_meta.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--report-at", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--min-class", type=int, default=15, help="skip AUC at t if a class has fewer calls")
    ap.add_argument("--models-dir", default="models/audio/streaming")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    d = np.load(args.chunks, allow_pickle=True)
    X4, M = d["X"], d["mask"]
    N, T, L, D = X4.shape
    X = X4.reshape(N, T, L * D)                                          # concat stored layers
    meta = pd.read_csv(args.meta, dtype={"id": str})
    if len(meta) != N or not (meta["id"].to_numpy() == d["ids"].astype(str)).all():
        raise SystemExit("chunk file and audio_meta.csv are not aligned - rerun export_audio_features")
    y = meta["y"].to_numpy().astype(int)
    sp = meta["split"].to_numpy()
    idx = {k: np.where(sp == k)[0] for k in ("train", "val", "test", "aslc_dev", "aslc_test")}
    dur = meta["duration_s"].to_numpy(float)
    print({k: len(v) for k, v in idx.items()}, "| features per second:", L * D, "| layers:", d["layers"].tolist())

    # normalisation from VG train, valid seconds only
    vt = X[idx["train"]][M[idx["train"]]]
    mu, sd = vt.astype(np.float32).mean(0), vt.astype(np.float32).std(0) + 1e-5

    # ---------------- GRU ensemble
    out_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "norm.npz", mu=mu, sd=sd)
    P_gru = []
    for s in range(args.seeds):
        m = train_gru(X, M, y, idx["train"], idx["val"], mu, sd, seed=s, device=device, epochs=args.epochs)
        torch.save(m.state_dict(), out_dir / f"gru_seed{s}.pt")
        P_gru.append(gru_predict(m, X, M, mu, sd, device))
        print(f"  GRU seed {s + 1}/{args.seeds} done")
    P_gru = np.mean(P_gru, 0)
    (out_dir / "config.json").write_text(json.dumps({"layers": d["layers"].tolist(), "max_sec": int(T),
                                                     "seeds": args.seeds, "d_in": int(L * D)}, indent=2))

    # ---------------- per-second evaluation
    sign = 1 if roc_auc_score(y[idx["train"]], dur[idx["train"]]) >= 0.5 else -1
    rows, ckpt = [], {}
    for t in range(1, T + 1):
        run = M[:, t - 1]                                                # still running at t
        cum = (X[:, :t] * M[:, :t, None]).sum(1) / np.maximum(M[:, :t].sum(1), 1)[:, None]
        tr = idx["train"][run[idx["train"]]]
        row = {"second": t}
        if min((y[tr] == 0).sum(), (y[tr] == 1).sum()) >= args.min_class:
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(cum[tr], y[tr])
            p_lr = lr.predict_proba(cum)[:, 1]
        else:
            p_lr = None
        for name in ("test", "aslc_dev"):
            ev = idx[name][run[idx[name]]]
            n0, n1 = int((y[ev] == 0).sum()), int((y[ev] == 1).sum())
            key = "vg_test" if name == "test" else name
            row[f"{key}_n_legit"], row[f"{key}_n_fraud"] = n0, n1
            ok = min(n0, n1) >= args.min_class
            row[f"{key}_gru"] = round(safe_auc(y[ev], P_gru[ev, t - 1]), 4) if ok else np.nan
            row[f"{key}_cummean_lr"] = round(safe_auc(y[ev], p_lr[ev]), 4) if ok and p_lr is not None else np.nan
            row[f"{key}_duration_oracle"] = round(safe_auc(y[ev], sign * dur[ev]), 4) if ok else np.nan
        rows.append(row)
        if t in args.report_at:                                          # declared checkpoints: ASLC test once
            ev = idx["aslc_test"][run[idx["aslc_test"]]]
            if min((y[ev] == 0).sum(), (y[ev] == 1).sum()) >= args.min_class:
                ckpt[f"{t}s"] = {
                    "n": int(len(ev)),
                    "gru_auc": round(safe_auc(y[ev], P_gru[ev, t - 1]), 4),
                    "gru_ci95": auc_ci(y[ev], P_gru[ev, t - 1]),
                    "cummean_lr_auc": round(safe_auc(y[ev], p_lr[ev]), 4) if p_lr is not None else None,
                    "cummean_lr_ci95": auc_ci(y[ev], p_lr[ev]) if p_lr is not None else None,
                    "duration_oracle_auc": round(safe_auc(y[ev], sign * dur[ev]), 4)}

    df = pd.DataFrame(rows)
    df.to_csv("artifacts/streaming_auc_by_second.csv", index=False)
    show = ["second", "vg_test_n_legit", "vg_test_n_fraud", "vg_test_gru", "vg_test_cummean_lr",
            "aslc_dev_n_legit", "aslc_dev_n_fraud", "aslc_dev_gru", "aslc_dev_cummean_lr", "aslc_dev_duration_oracle"]
    print("\n" + df[show].to_string(index=False))
    print("\nASLC test at the declared checkpoints:\n" + json.dumps(ckpt, indent=2))
    Path("artifacts/streaming_results.json").write_text(json.dumps({"checkpoints_aslc_test": ckpt,
                                                                    "per_second": rows}, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(df.second, df.vg_test_gru, "o-", c="#2563eb", label="VishGuard test - GRU")
        ax.plot(df.second, df.aslc_dev_gru, "s-", c="#dc2626", label="ASLC dev - GRU")
        ax.plot(df.second, df.aslc_dev_cummean_lr, "s--", c="#f59e0b", label="ASLC dev - running mean + LR")
        ax.plot(df.second, df.aslc_dev_duration_oracle, ":", c="gray", label="ASLC dev - length cheat (not usable live)")
        ax.axhline(0.5, ls=":", c="black", lw=0.8)
        ax.set_xlabel("seconds of the call heard"); ax.set_ylabel("AUC (calls still running)")
        ax.set_ylim(0.3, 1.02); ax.legend(fontsize=8, loc="lower right")
        ax.set_title("How early can a call be flagged?")
        plt.tight_layout(); plt.savefig("artifacts/streaming_auc_by_second.png", dpi=150)
        print("plot saved: artifacts/streaming_auc_by_second.png")
    except ImportError:
        pass

    try:
        import mlflow
        mlflow.set_experiment("vishguard-audio-models")
        with mlflow.start_run(run_name="streaming"):
            mlflow.log_params({"layers": " ".join(map(str, d["layers"].tolist())), "max_sec": int(T), "seeds": args.seeds})
            for r in rows:
                for k in ("vg_test_gru", "aslc_dev_gru", "aslc_dev_cummean_lr"):
                    if not np.isnan(r[k]):
                        mlflow.log_metric(k, r[k], step=r["second"])
            mlflow.log_artifact("artifacts/streaming_auc_by_second.csv")
            mlflow.log_artifact("artifacts/streaming_results.json")
            if Path("artifacts/streaming_auc_by_second.png").exists():
                mlflow.log_artifact("artifacts/streaming_auc_by_second.png")
        print("logged to MLflow experiment 'vishguard-audio-models'")
    except Exception as e:
        print("MLflow logging skipped:", e)


if __name__ == "__main__":
    main()
