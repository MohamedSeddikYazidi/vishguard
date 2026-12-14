"""Score WAV files with the trained audio models (for the demo / final pipeline).

    python -m src.models.predict_audio path\\to\\call.wav
    python -m src.models.predict_audio data\\some_folder --name crop8 --out artifacts\\demo_preds.csv

Uses the same preprocessing as training (16 kHz mono, silence trim, the model set's crop),
frozen XLS-R, then the saved logistic-regression and weighted-layer MLP models.
"""
from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.ssl_embeddings import load_wav, make_embedder
from src.models.train_audio_models import build_wmlp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="WAV files or folders")
    ap.add_argument("--name", default="crop8", help="model set in models/audio/")
    ap.add_argument("--models-dir", default="models/audio")
    ap.add_argument("--top-db", type=float, default=30)
    ap.add_argument("--out", default=None, help="optional CSV for the scores")
    args = ap.parse_args()

    import torch

    mdir = Path(args.models_dir) / args.name
    cfg = json.loads((mdir / "config.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    files = []
    for x in args.inputs:
        p = Path(x)
        files += sorted(p.glob("*.wav")) if p.is_dir() else [p]
    if not files:
        raise SystemExit("no .wav files found")

    embed, n_layers, n_feat = make_embedder(Namespace(model="xlsr", normalize=True), device)
    lr = joblib.load(mdir / f"lr_L{cfg['layer']}.joblib")
    seeds = sorted(mdir.glob("wmlp_seed*.pt"))
    mlps = []
    if seeds:
        nz = np.load(mdir / "wmlp_norm.npz")
        mu, sd = torch.tensor(nz["mu"], device=device), torch.tensor(nz["sd"], device=device)
        for s in seeds:
            m = build_wmlp(n_layers, n_feat).to(device)
            m.load_state_dict(torch.load(s, map_location=device))
            m.eval()
            mlps.append(m)
    results = json.loads(Path(f"artifacts/audio_models_{args.name}.json").read_text()) \
        if Path(f"artifacts/audio_models_{args.name}.json").exists() else {"models": {}}
    thr_mlp = results["models"].get("p_wmlp", {}).get("threshold_from_vg_val", 0.5)

    rows = []
    for f in files:
        wins, _ = load_wav(f, True, args.top_db, 30, cfg.get("crop_sec", 8), 1,
                           cfg.get("crop_pos", "center"))
        v = torch.stack([embed(w, fp16=False) for w in wins]).mean(0)      # (L, 2D)
        feat = v.cpu().numpy().astype(np.float32)
        p_lr = float(lr["model"].predict_proba(feat[cfg["layer"]][None])[0, 1])
        row = {"file": str(f), "p_lr": round(p_lr, 4), "lr_fraud": int(p_lr >= lr["threshold"])}
        if mlps:
            with torch.no_grad():
                x = (v[None].to(device) - mu) / sd
                p_m = float(np.mean([torch.sigmoid(m(x)).item() for m in mlps]))
            row.update({"p_wmlp": round(p_m, 4), "wmlp_fraud": int(p_m >= thr_mlp)})
        rows.append(row)
        print(row)

    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print("saved", args.out)
    print("\nNote: these models were trained on synthetic (TTS) calls; scores on real speech are not validated.")


if __name__ == "__main__":
    main()
