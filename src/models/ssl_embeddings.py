"""Frozen SSL embeddings (XLS-R / Whisper) + layer sweep + final ASLC test report.

Save as src/models/ssl_embeddings.py and run from the repo root:

    python -m src.models.ssl_embeddings --model xlsr
    python -m src.models.ssl_embeddings --model whisper
    python -m src.models.ssl_embeddings --model xlsr --no-normalize     # ablation
    python -m src.models.ssl_embeddings --model xlsr --eval-only        # skip extraction
    python -m src.models.ssl_embeddings --model xlsr --crop-sec 8 --fp32   # fixed-length crops (no duration leak)
    python -m src.models.ssl_embeddings --model xlsr --crop-sec 4 --n-crops 3 --fp32

Needs: pip install transformers librosa soundfile tqdm matplotlib

Protocol
- Extraction: 16 kHz mono, silence trimmed, frozen encoder in fp16, batch size 1, 30 s cap.
  Per layer: mean + std over time. Resumable (partial file every 250 files).
- Robustness (this version): a file whose fp16 forward pass gives NaN/inf is recomputed in fp32;
  values are clipped to the float16 range before storage (counted and reported); on resume, files
  already stored with non-finite values are recomputed automatically; layers that still contain
  non-finite values are skipped in the sweep instead of crashing the run.
- Fixed-length crops (--crop-sec): after trimming, every file is reduced to the same
  window length (centre window, or --n-crops evenly spaced windows averaged), so the
  embedding cannot encode call duration. Files shorter than the window are tiled
  (repeated), not zero-padded, because padding length would leak duration again.
- --fp32 skips the fp16 attempt (on the GTX 1650 every file failed in fp16 and was redone).
- Train on VISHGUARD train+val. ASLC is split 50/50 into dev / test (stratified, seed 0,
  saved to artifacts/aslc_dev_test.json). Layer chosen on ASLC dev only; ASLC test is
  reported once, with a bootstrap 95% CI.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

SR = 16_000
FP16_MAX = 6e4  # float16 overflows at 65,504
VG_ROOT = Path("data/vishguard")
ASLC_ROOT = Path("data/arabic_scam")
SPLITS = Path("src/data/splits.json")
FEAT_DIR = Path("artifacts/features")
META = FEAT_DIR / "ssl_meta.csv"
ASLC_SPLIT = Path("artifacts/aslc_dev_test.json")


# --------------------------------------------------------------------------- helpers
def nonfinite_rows(feats: np.ndarray) -> np.ndarray:
    """Boolean mask of files that contain any NaN/inf (any layer, any feature)."""
    return ~np.isfinite(feats).all(axis=(1, 2))


def nonfinite_layers(feats: np.ndarray) -> np.ndarray:
    """Indices of layers that contain any NaN/inf."""
    return np.where(~np.isfinite(feats).all(axis=(0, 2)))[0]


# --------------------------------------------------------------------------- files
def build_meta() -> pd.DataFrame:
    from src.evaluation.eval_aslc_v2 import load_aslc  # exact same ASLC loader as the eval scripts

    vg = pd.DataFrame(json.loads((VG_ROOT / "annotations_with_audio.json").read_text(encoding="utf-8")))
    vg["y"] = (vg["type"] == "fraudulent").astype(int)
    aslc = load_aslc(ASLC_ROOT, None)
    meta = pd.concat(
        [
            pd.DataFrame({"corpus": "vishguard", "id": vg["id"].astype(str), "y": vg["y"],
                          "dialect": vg["language"].astype(str),
                          "wav": [str(VG_ROOT / "audio" / f"{i}.wav") for i in vg["id"]]}),
            pd.DataFrame({"corpus": "aslc", "id": aslc.index.astype(str), "y": aslc["y"],
                          "dialect": aslc["dialect"], "wav": aslc["wav"].astype(str)}),
        ],
        ignore_index=True,
    )
    missing = [p for p in meta["wav"] if not Path(p).exists()]
    assert not missing, f"{len(missing)} missing files, e.g. {missing[:3]}"
    print(f"{len(meta)} files ({(meta.corpus == 'vishguard').sum()} vishguard + {(meta.corpus == 'aslc').sum()} aslc)")
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    meta.drop(columns="wav").to_csv(META, index=False)
    return meta


# --------------------------------------------------------------------------- extraction
def make_embedder(args, device):
    import torch

    if args.model == "xlsr":
        from transformers import Wav2Vec2Model

        enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device).eval()
        n_layers, dim = enc.config.num_hidden_layers + 1, enc.config.hidden_size

        @torch.inference_mode()
        def embed(y, fp16=True):
            x = torch.from_numpy(y)
            if args.normalize:
                x = (x - x.mean()) / (x.std() + 1e-7)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda" and fp16)):
                hs = enc(x[None].to(device), output_hidden_states=True).hidden_states
            hs = torch.stack(hs)[:, 0].float()  # (L, T, D)
            return torch.cat([hs.mean(1), hs.std(1, unbiased=False)], dim=-1)

    else:
        from transformers import WhisperFeatureExtractor, WhisperModel

        fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
        enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(device).eval()
        n_layers, dim = enc.config.encoder_layers + 1, enc.config.d_model

        @torch.inference_mode()
        def embed(y, fp16=True):
            f = fe(y, sampling_rate=SR, return_tensors="pt").input_features  # padded to 30 s
            with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda" and fp16)):
                hs = enc(f.to(device), output_hidden_states=True).hidden_states
            n = min(1500, max(1, int(np.ceil(len(y) / 320))))  # frames covering real audio only
            hs = torch.stack(hs)[:, 0, :n].float()
            return torch.cat([hs.mean(1), hs.std(1, unbiased=False)], dim=-1)

    return embed, n_layers, 2 * dim


def load_wav(path, trim: bool, top_db: float, max_sec: int,
             crop_sec: float = 0, n_crops: int = 1, crop_pos: str = "auto") -> tuple[list[np.ndarray], bool]:
    """Returns (list of waveforms to embed, tiled_flag).

    Without cropping: one waveform, capped at max_sec (original behaviour).
    With cropping: n_crops windows of exactly crop_sec seconds taken from the trimmed audio.
      crop_pos 'spread' : windows evenly spaced from start to end (may overlap in short calls,
                          and the overlap depends on duration)
      crop_pos 'center' / 'start' / 'end' : ONE contiguous block of n_crops * crop_sec seconds,
                          split into non-overlapping windows, taken from the middle / the
                          beginning / the end of the call
      'auto' = 'center' when n_crops == 1, 'spread' otherwise (the earlier behaviour).
    Files shorter than what is needed are tiled, so input length never depends on duration.
    """
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if trim:
        iv = librosa.effects.split(y, top_db=top_db)
        if len(iv):
            y = np.concatenate([y[s:e] for s, e in iv])
    if len(y) < 1600:
        y = np.pad(y, (0, 1600 - len(y)))

    if not crop_sec:
        return [y[: max_sec * SR].astype(np.float32)], False

    L = int(round(crop_sec * SR))
    pos = resolve_pos(crop_pos, n_crops)
    need = L if pos == "spread" else L * n_crops
    tiled = len(y) < need
    if tiled:
        y = np.tile(y, int(np.ceil(need / len(y))))[:need]
    if pos == "spread":
        starts = [(len(y) - L) // 2] if n_crops <= 1 else np.linspace(0, len(y) - L, n_crops).astype(int).tolist()
    else:
        b0 = {"center": (len(y) - need) // 2, "start": 0, "end": len(y) - need}[pos]
        starts = [b0 + k * L for k in range(n_crops)]
    return [y[s:s + L].astype(np.float32) for s in starts], tiled


def resolve_pos(crop_pos: str, n_crops: int) -> str:
    if crop_pos == "auto":
        return "center" if n_crops <= 1 else "spread"
    return crop_pos


def extract(args, meta: pd.DataFrame, out: Path) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "(CPU: expect hours)")
    embed, n_layers, n_feat = make_embedder(args, device)
    print(f"{args.model}: {n_layers} layers x {n_feat} features")

    part = out.with_suffix(".partial.npz")
    n = len(meta)
    if part.exists():
        d = np.load(part)
        feats, done = d["feats"], d["done"].copy()
        if "top_db" in d.files and float(d["top_db"]) != args.top_db:
            raise SystemExit(f"partial file was built with --top-db {float(d['top_db']):g}, "
                             f"you passed {args.top_db:g}. Use the same value or delete {part}.")
        for k, v in (("crop_sec", args.crop_sec), ("n_crops", args.n_crops)):
            if k in d.files and float(d[k]) != float(v):
                raise SystemExit(f"partial file was built with --{k.replace('_', '-')} {float(d[k]):g}, "
                                 f"you passed {v:g}. Use the same value or delete {part}.")
        if "crop_pos" in d.files and str(d["crop_pos"]) != args.crop_pos:
            raise SystemExit(f"partial file was built with --crop-pos {d['crop_pos']}, you passed "
                             f"{args.crop_pos}. Use the same value or delete {part}.")
        bad = nonfinite_rows(feats)
        if bad.any():
            print(f"resuming: {bad.sum()} stored files contain NaN/inf -> they will be recomputed")
            done &= ~bad
            feats[bad] = 0
        print(f"resuming: {done.sum()}/{n} done")
    else:
        feats = np.zeros((n, n_layers, n_feat), dtype=np.float16)
        done = np.zeros(n, dtype=bool)

    def save_partial():
        np.savez(part, feats=feats, done=done, top_db=args.top_db,
                 crop_sec=args.crop_sec, n_crops=args.n_crops, crop_pos=args.crop_pos)

    failed, n_fp32, n_clip, n_tiled, t0 = [], 0, 0, 0, time.time()
    if args.crop_sec:
        print(f"fixed-length input: {args.n_crops} x {args.crop_sec:g} s per file "
              f"(position: {resolve_pos(args.crop_pos, args.n_crops)}"
              f"{', averaged' if args.n_crops > 1 else ''})")
    if args.fp32:
        print("precision: fp32 only (fp16 attempt skipped)")
    for i in tqdm(range(n)):
        if done[i]:
            continue
        try:
            wins, tiled = load_wav(meta.at[i, "wav"], args.trim, args.top_db, args.max_sec,
                                   args.crop_sec, args.n_crops, args.crop_pos)
            n_tiled += int(tiled)
            vs = []
            for w in wins:
                v = embed(w, fp16=not args.fp32)
                if not torch.isfinite(v).all() and not args.fp32:  # fp16 broke: retry in fp32
                    v = embed(w, fp16=False)
                    n_fp32 += 1
                vs.append(v)
            v = torch.stack(vs).mean(0).cpu().numpy()
            if not np.isfinite(v).all():
                raise ValueError("non-finite features even in fp32")
            n_clip += int((np.abs(v) > FP16_MAX).sum())
            feats[i] = np.clip(v, -FP16_MAX, FP16_MAX).astype(np.float16)
            done[i] = True
        except Exception as e:
            failed.append((i, meta.at[i, "wav"], repr(e)))
            if "out of memory" in repr(e).lower():
                torch.cuda.empty_cache()
        if (i + 1) % 250 == 0:
            save_partial()
    save_partial()
    print(f"done {done.sum()}/{n} in {(time.time() - t0) / 60:.1f} min | failed: {len(failed)} | "
          f"fp32 retries: {n_fp32} | values clipped to float16 range: {n_clip}"
          + (f" | files shorter than the crop (tiled): {n_tiled}" if args.crop_sec else ""))
    for f in failed[:10]:
        print("  ", f)
    assert done.all(), "some files failed; fix them and re-run (progress is kept)"

    bad_layers = nonfinite_layers(feats)
    if len(bad_layers):
        print(f"WARNING: layers {bad_layers.tolist()} still contain NaN/inf; they will be skipped in the sweep")
    np.savez(out, feats=feats, ids=meta["id"].values, corpus=meta["corpus"].values, y=meta["y"].values)
    print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB) {feats.shape}")


# --------------------------------------------------------------------------- evaluation
def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def eer(yt, s) -> float:
    fpr, tpr, _ = roc_curve(yt, s)
    k = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[k] + 1 - tpr[k]) / 2)


def evaluate(out: Path, tag: str, model: str, trim: bool) -> None:
    d = np.load(out, allow_pickle=True)
    feats, ids, corpus, y = d["feats"], d["ids"].astype(str), d["corpus"], d["y"]
    meta = pd.read_csv(META, dtype={"id": str})
    assert (meta["id"].values == ids).all(), "meta / features order mismatch"

    sp = json.loads(SPLITS.read_text(encoding="utf-8"))
    sets = {k: set(map(str, sp[k])) for k in ("train", "val", "test")}
    vg_idx = np.where(corpus == "vishguard")[0]
    tr = np.array([i for i in vg_idx if ids[i] in sets["train"] | sets["val"]])
    te = np.array([i for i in vg_idx if ids[i] in sets["test"]])

    a_idx = np.where(corpus == "aslc")[0]
    if ASLC_SPLIT.exists():
        s = json.loads(ASLC_SPLIT.read_text())
        dev, tst = np.array(s["dev"]), np.array(s["test"])
    else:
        strat = meta.loc[a_idx, "y"].astype(str) + "_" + meta.loc[a_idx, "dialect"]
        if strat.value_counts().min() < 2:
            strat = meta.loc[a_idx, "y"]
        dev, tst = train_test_split(a_idx, test_size=0.5, stratify=strat, random_state=0)
        ASLC_SPLIT.parent.mkdir(parents=True, exist_ok=True)
        ASLC_SPLIT.write_text(json.dumps({"dev": dev.tolist(), "test": tst.tolist()}))
    print(f"VISHGUARD train+val {len(tr)}, test {len(te)} | ASLC dev {len(dev)}, test {len(tst)}")

    # ---- layer sweep: only VISHGUARD test and ASLC *dev* are looked at
    rows = []
    for L in tqdm(range(feats.shape[1]), desc="layers"):
        if not np.isfinite(feats[:, L]).all():
            print(f"layer {L}: contains NaN/inf, skipped")
            rows.append({"layer": L, "vg_test_auc": np.nan, "aslc_dev_auc": np.nan,
                         "aslc_dev_pred_fraud_rate": np.nan})
            continue
        X = feats[:, L, :].astype(np.float32)
        m = clf().fit(X[tr], y[tr])
        p_dev = m.predict_proba(X[dev])[:, 1]
        rows.append({"layer": L,
                     "vg_test_auc": roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]),
                     "aslc_dev_auc": roc_auc_score(y[dev], p_dev),
                     "aslc_dev_pred_fraud_rate": float((p_dev >= 0.5).mean())})
    sweep = pd.DataFrame(rows).round(4)
    assert sweep["aslc_dev_auc"].notna().any(), "every layer contains NaN/inf; re-run extraction"
    Path("artifacts").mkdir(exist_ok=True)
    sweep.to_csv(f"artifacts/ssl_layer_sweep_{tag}.csv", index=False)
    print("\n" + sweep.to_string(index=False))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(sweep.layer, sweep.vg_test_auc, "o-", label="VISHGUARD test AUC")
        ax.plot(sweep.layer, sweep.aslc_dev_auc, "s-", label="ASLC dev AUC (transfer)")
        ax.axhline(0.5, ls=":", c="gray")
        ax.set_xlabel("layer"); ax.set_ylabel("AUC"); ax.legend()
        ax.set_title(f"{model}: layer sweep (ASLC dev half only)")
        plt.tight_layout()
        plt.savefig(f"artifacts/ssl_layer_sweep_{tag}.png", dpi=150)
        print(f"plot saved: artifacts/ssl_layer_sweep_{tag}.png")
    except ImportError:
        print("matplotlib not installed, plot skipped")

    # ---- final: best layer by DEV, scored once on the untouched ASLC test half
    best = int(sweep.loc[sweep.aslc_dev_auc.idxmax(), "layer"])
    print(f"\nselected layer (by ASLC dev AUC): {best}")
    X = feats[:, best, :].astype(np.float32)
    m = clf().fit(X[tr], y[tr])
    s_vg, s_a, yt = m.predict_proba(X[te])[:, 1], m.predict_proba(X[tst])[:, 1], y[tst]

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        b = rng.integers(0, len(tst), len(tst))
        if len(set(yt[b])) == 2:
            boot.append(roc_auc_score(yt[b], s_a[b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    result = {"model": model, "trim": trim, "layer": best,
              "vishguard_test_auc": round(roc_auc_score(y[te], s_vg), 4),
              "aslc_test_auc": round(roc_auc_score(yt, s_a), 4),
              "aslc_test_auc_ci95": [round(float(lo), 3), round(float(hi), 3)],
              "aslc_test_eer": round(eer(yt, s_a), 4),
              "aslc_test_pred_fraud_rate": round(float((s_a >= 0.5).mean()), 3),
              "aslc_test_true_fraud_rate": round(float(yt.mean()), 3)}
    print(json.dumps(result, indent=2))
    Path(f"artifacts/ssl_result_{tag}.json").write_text(json.dumps(result, indent=2))

    print("\nPer-dialect AUC (ASLC test):")
    dl = meta.loc[tst, "dialect"].values
    for name in sorted(set(dl)):
        k = dl == name
        if len(set(yt[k])) == 2:
            print(f"  {name:<12} n={k.sum():<4} {roc_auc_score(yt[k], s_a[k]):.3f}")
    print("\nReference: MFCC + trim gave ASLC transfer AUC 0.59. Trust a gain only if the CI lower bound is above it.")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["xlsr", "whisper"], default="xlsr")
    ap.add_argument("--no-trim", dest="trim", action="store_false", help="disable silence trimming")
    ap.add_argument("--top-db", type=float, default=30,
                    help="silence threshold for trimming (ablation_audio_v3.py 'trim' used 35; keep the same value "
                         "for a whole extraction, a partial file built with another value is refused)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false", help="xlsr: skip per-utterance normalization")
    ap.add_argument("--max-sec", type=int, default=30)
    ap.add_argument("--eval-only", action="store_true", help="skip extraction, use the saved .npz")
    ap.add_argument("--crop-sec", type=float, default=0,
                    help="fixed window length in seconds (0 = off, use the whole call up to --max-sec)")
    ap.add_argument("--n-crops", type=int, default=1,
                    help="with --crop-sec: number of evenly spaced windows to average (1 = centre window)")
    ap.add_argument("--crop-pos", choices=["auto", "center", "start", "end", "spread"], default="auto",
                    help="with --crop-sec: where the windows come from (auto = center for 1 crop, spread for more)")
    ap.add_argument("--fp32", action="store_true", help="skip the fp16 attempt (faster on GTX 16xx cards)")
    args = ap.parse_args()

    tag = f"{args.model}_trim{int(args.trim)}" + ("" if args.model == "whisper" else f"_norm{int(args.normalize)}")
    if args.crop_sec:
        tag += f"_crop{args.crop_sec:g}x{args.n_crops}"
        if args.crop_pos != "auto":   # existing tags (auto) stay unchanged
            tag += f"_{args.crop_pos}"
    out = FEAT_DIR / f"ssl_{tag}.npz"
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        meta = build_meta()
        extract(args, meta, out)
    evaluate(out, tag, args.model, args.trim)


if __name__ == "__main__":
    main()