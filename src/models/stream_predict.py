"""Live demo: fraud probability second by second for one WAV file.

    python -m src.models.stream_predict data\\vishguard\\audio\\lot1_en_fraud_001.wav
    python -m src.models.stream_predict my_call.wav --alert 0.8

Each second of (silence-trimmed) audio is embedded on its own with frozen XLS-R and fed to
the causal GRU ensemble, exactly as a phone system would see the call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.models.extract_chunks import chunk, load_trimmed, make_chunk_embedder
from src.models.train_streaming import build_gru


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--models-dir", default="models/audio/streaming")
    ap.add_argument("--alert", type=float, default=0.8, help="probability that raises an alert")
    ap.add_argument("--top-db", type=float, default=30)
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = Path(args.models_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    nz = np.load(mdir / "norm.npz")
    mu, sd = torch.tensor(nz["mu"], device=device), torch.tensor(nz["sd"], device=device)
    models = []
    for p in sorted(mdir.glob("gru_seed*.pt")):
        m = build_gru(cfg["d_in"]).to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
        models.append(m)

    embed = make_chunk_embedder(cfg["layers"], True, device)
    c = chunk(load_trimmed(args.wav, args.top_db, cfg["max_sec"]))
    if not len(c):
        raise SystemExit("less than 1 s of speech after trimming")
    feats = embed(c).reshape(len(c), -1)                                 # (seconds, d_in)

    states = [None] * len(models)
    alerted = False
    print(f"{args.wav}: {len(c)} s of speech (max {cfg['max_sec']} s)")
    with torch.no_grad():
        for t in range(len(c)):
            x = (torch.tensor(feats[t], device=device) - mu) / sd
            ps = []
            for k, m in enumerate(models):                               # one step, keeping the GRU state
                logit, states[k] = m(x[None, None], states[k])
                ps.append(torch.sigmoid(logit).item())
            p = float(np.mean(ps))
            bar = "#" * int(round(p * 30))
            flag = ""
            if p >= args.alert and not alerted:
                flag, alerted = "  <-- ALERT: likely vishing", True
            print(f"  {t + 1:>2} s  p_fraud={p:.3f}  {bar}{flag}")
    print("\nNote: trained on synthetic (TTS) calls only; not validated on real phone calls.")


if __name__ == "__main__":
    main()
