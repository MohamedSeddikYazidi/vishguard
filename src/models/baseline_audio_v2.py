"""[v2: adds --crop-seconds length control] Audio baseline: MFCC (+delta) mean/std pooled -> scaler -> LR or SVM.

    python -m src.models.baseline_audio_v2                       # clean audio
    python -m src.models.baseline_audio_v2 --telephony           # 300-3400 Hz bandpass (removes >4 kHz TTS traces)
    python -m src.models.baseline_audio_v2 --model svm
    python -m src.models.baseline_audio_v2 --crop-seconds 10     # length-controlled

Comparing clean vs --telephony is a first, cheap test of reliance on TTS/high-frequency artifacts (RQ3).
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation.metrics import evaluate, save_results

SR = 16_000
_BP = butter(8, [300, 3400], btype="bandpass", fs=SR, output="sos")


def mfcc_features(path: str, telephony: bool, crop_s: float | None = None) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    if crop_s:  # length control: keep only the first crop_s seconds (removes the duration shortcut)
        x = x[: int(crop_s * SR)]
    if telephony:
        x = sosfiltfilt(_BP, x)
    m = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=40, n_fft=512, hop_length=160)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype("float32")


def features_for(ids: list[str], audio_dir: Path, telephony: bool, cache: Path, crop_s: float | None = None) -> np.ndarray:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["ids"]) == ids:
            return z["X"]
    X = np.stack(Parallel(n_jobs=-1)(delayed(mfcc_features)(str(audio_dir / f"{i}.wav"), telephony, crop_s) for i in ids))
    np.savez(cache, ids=np.array(ids, dtype=object), X=X)
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/vishguard")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--model", choices=["lr", "svm"], default="lr")
    ap.add_argument("--telephony", action="store_true")
    ap.add_argument("--crop-seconds", type=float, default=None,
                    help="use only the first N seconds of every call (10 is safe: the shortest call is 10.0 s)")
    args = ap.parse_args()

    root = Path(args.root)
    df = pd.DataFrame(json.loads((root / "annotations_with_audio.json").read_text(encoding="utf-8")))
    df["y"] = (df["type"] == "fraudulent").astype(int)
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    df = df.set_index("id").loc[sp["train"] + sp["val"] + sp["test"]].reset_index()

    tag = ("tel" if args.telephony else "clean") + (f"_c{args.crop_seconds:g}" if args.crop_seconds else "")
    X = features_for(list(df["id"]), root / "audio", args.telephony, Path(f"artifacts/features/mfcc_{tag}.npz"),
                     args.crop_seconds)
    split = np.array(["train"] * len(sp["train"]) + ["val"] * len(sp["val"]) + ["test"] * len(sp["test"]))
    y, lang = df["y"].to_numpy(), df["language"].to_numpy()

    grid = (0.01, 0.1, 1, 10) if args.model == "lr" else (0.1, 1, 10)
    best = None
    for C in grid:  # tuned on val only
        clf = LogisticRegression(C=C, max_iter=5000) if args.model == "lr" else SVC(C=C, probability=True, random_state=0)
        model = make_pipeline(StandardScaler(), clf).fit(X[split == "train"], y[split == "train"])
        f1 = evaluate(y[split == "val"], model.predict_proba(X[split == "val"])[:, 1])["macro_f1"]
        print(f"C={C:<5} val macro-F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, model)
    _, C, model = best

    name = f"audio_mfcc_{args.model}_{tag}"
    for s in ("val", "test"):
        k = split == s
        res = evaluate(y[k], model.predict_proba(X[k])[:, 1], lang[k])
        print(f"\n[{name}] {s}: {res}")
        save_results(name, s, res, {"C": C, "telephony": args.telephony, "model": args.model, "crop_seconds": args.crop_seconds})


if __name__ == "__main__":
    main()