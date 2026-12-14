"""Second-by-second XLS-R features for streaming detection.

For every call: 16 kHz mono, silence trimmed, first --max-sec seconds cut into
non-overlapping 1 s chunks. Each chunk goes through frozen XLS-R on its own (a live
system only has the audio heard so far), and the frame mean of a few layers is kept.
Only full seconds are kept, so a call's last partial second never leaks its length.

    python -m src.models.extract_chunks                   # 20 s, layers 9 12 15
    python -m src.models.extract_chunks --max-sec 15 --layers 9 15

Output: artifacts/features/chunks_xlsr_<max-sec>s.npz
    X     (N, T, n_layers, 1024) float16   chunk features
    mask  (N, T) bool                      True where that second exists in the call
    ids, corpus, y, layers
Resumable (partial file every 250 calls).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.models.ssl_embeddings import SR, build_meta

FEAT_DIR = Path("artifacts/features")


def load_trimmed(path, top_db: float, max_sec: int) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    iv = librosa.effects.split(y, top_db=top_db)
    if len(iv):
        y = np.concatenate([y[s:e] for s, e in iv])
    return y[: max_sec * SR].astype(np.float32)


def chunk(y: np.ndarray) -> np.ndarray:
    n = len(y) // SR                                   # full seconds only
    return y[: n * SR].reshape(n, SR) if n else np.zeros((0, SR), np.float32)


def make_chunk_embedder(layers, normalize, device):
    import torch
    from transformers import Wav2Vec2Model

    enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device).eval()

    @torch.inference_mode()
    def embed(chunks: np.ndarray) -> np.ndarray:        # (n, SR) -> (n, n_layers, 1024)
        x = torch.from_numpy(chunks).to(device)
        if normalize:                                   # each second normalised on its own
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        hs = enc(x, output_hidden_states=True).hidden_states
        return torch.stack([hs[l].mean(1) for l in layers], 1).float().cpu().numpy()

    return embed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sec", type=int, default=20)
    ap.add_argument("--layers", type=int, nargs="+", default=[9, 12, 15])
    ap.add_argument("--top-db", type=float, default=30)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "(CPU: slow)")
    meta = build_meta()
    n, T, L = len(meta), args.max_sec, len(args.layers)
    out = FEAT_DIR / f"chunks_xlsr_{T}s.npz"
    part = out.with_suffix(".partial.npz")

    if part.exists():
        d = np.load(part)
        if list(d["layers"]) != args.layers or int(d["max_sec"]) != T:
            raise SystemExit(f"{part} was built with other --layers/--max-sec; delete it or use the same values")
        X, mask, done = d["X"], d["mask"], d["done"].copy()
        print(f"resuming: {done.sum()}/{n} done")
    else:
        X = np.zeros((n, T, L, 1024), np.float16)
        mask = np.zeros((n, T), bool)
        done = np.zeros(n, bool)

    embed = make_chunk_embedder(args.layers, args.normalize, device)
    failed, t0 = [], time.time()
    for i in tqdm(range(n)):
        if done[i]:
            continue
        try:
            c = chunk(load_trimmed(meta.at[i, "wav"], args.top_db, T))
            if len(c):
                X[i, : len(c)] = embed(c).astype(np.float16)
                mask[i, : len(c)] = True
            done[i] = True
        except Exception as e:
            failed.append((i, repr(e)))
            if "out of memory" in repr(e).lower():
                torch.cuda.empty_cache()
        if (i + 1) % 250 == 0:
            np.savez(part, X=X, mask=mask, done=done, layers=args.layers, max_sec=T)
    np.savez(part, X=X, mask=mask, done=done, layers=args.layers, max_sec=T)
    print(f"done {done.sum()}/{n} in {(time.time() - t0) / 60:.1f} min | failed {len(failed)}")
    for f in failed[:10]:
        print("  ", f)
    assert done.all(), "some files failed; fix and re-run (progress is kept)"

    secs = mask.sum(1)
    print(f"seconds kept per call: median {np.median(secs):.0f}, min {secs.min()}, max {secs.max()}")
    print("calls still running at t seconds:", {t: int((secs >= t).sum()) for t in (1, 5, 10, 15, T)})
    np.savez(out, X=X, mask=mask, ids=meta["id"].values, corpus=meta["corpus"].values,
             y=meta["y"].values, layers=np.array(args.layers), max_sec=T)
    print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB) {X.shape}")


if __name__ == "__main__":
    main()
