"""[v3] Audio ablation: which preprocessing removes corpus-specific shortcuts?

One pass over every file computes MFCC features under several preprocessing recipes, then for each
recipe reports: (1) VISHGUARD test, (2) transfer to ASLC-448, (3) in-domain ASLC (5-fold CV).

    python -m src.models.ablation_audio_v3

Recipes (cumulative ideas, motivated by the EDA):
  base         v1 features
  crop10       first 10 s only                      -> removes the duration cue
  rms          per-file RMS loudness normalisation  -> removes the -17 vs -22 dBFS corpus gap
  drop_c0      drop MFCC c0 (energy coefficient)    -> removes direct loudness information
  trim         remove silent stretches (VAD split)  -> removes the silence-fraction cue (0.12 vs 0.38)
  rms_c0_trim  the three above together
  all_crop10   everything, plus the 10 s crop

Read the table by columns: a recipe is useful only if ASLC transfer AUC rises clearly above 0.5
while VISHGUARD test stays reasonable. Results also go to artifacts/results/ablation_audio_v3.csv.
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
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import evaluate

SR = 16_000
CONFIGS = {
    "base": {},
    "crop10": {"crop": 10},
    "rms": {"rms": True},
    "drop_c0": {"drop_c0": True},
    "trim": {"trim": True},
    "rms_c0_trim": {"rms": True, "drop_c0": True, "trim": True},
    "all_crop10": {"rms": True, "drop_c0": True, "trim": True, "crop": 10},
}


def load16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x


def featurize(path: str, configs: dict) -> dict:
    """Decode + resample once, then compute features for every recipe."""
    x0 = load16k(path)
    out = {}
    for name, c in configs.items():
        x = x0[: int(c["crop"] * SR)] if c.get("crop") else x0
        if c.get("trim"):
            iv = librosa.effects.split(x, top_db=35)
            if len(iv):
                x = np.concatenate([x[a:b] for a, b in iv])
        if c.get("rms"):
            x = x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * 0.1
        m = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=40, n_fft=512, hop_length=160)
        if c.get("drop_c0"):
            m = m[1:]
        d = librosa.feature.delta(m)
        out[name] = np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype("float32")
    return out


def extract(paths: list[Path], cache: Path) -> dict:
    key = np.array([str(p) for p in paths], dtype=object)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(key) and all(k in z for k in CONFIGS):
            return {k: z[k] for k in CONFIGS}
    rows = Parallel(n_jobs=-1)(delayed(featurize)(str(p), CONFIGS) for p in paths)
    feats = {k: np.stack([r[k] for r in rows]) for k in CONFIGS}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=key, **feats)
    return feats


def lr(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/vishguard")
    ap.add_argument("--aslc-root", default="data/arabic_scam")
    ap.add_argument("--splits", default="src/data/splits.json")
    args = ap.parse_args()

    root = Path(args.root)
    vg = pd.DataFrame(json.loads((root / "annotations_with_audio.json").read_text(encoding="utf-8")))
    vg["y"] = (vg["type"] == "fraudulent").astype(int)
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    vg = vg.set_index("id").loc[sp["train"] + sp["val"] + sp["test"]].reset_index()
    split = np.array(["train"] * len(sp["train"]) + ["val"] * len(sp["val"]) + ["test"] * len(sp["test"]))
    yv, lang = vg["y"].to_numpy(), vg["language"].to_numpy()

    aroot = Path(args.aslc_root)
    meta = pd.read_csv(aroot / "audio" / "audio_metadata.csv")
    files = {p.name: p for p in (aroot / "audio").rglob("*.wav")}
    meta["wav"] = meta["audio_path"].apply(lambda p: files.get(Path(str(p)).name))
    meta = meta.dropna(subset=["wav"]).reset_index(drop=True)
    ya = meta["label"].astype(str).str.lower().eq("scam").astype(int).to_numpy()

    print(f"extracting {len(CONFIGS)} recipes for {len(vg)} + {len(meta)} files (cached afterwards)...")
    Xv = extract([root / "audio" / f"{i}.wav" for i in vg["id"]], Path("artifacts/features/v3_vishguard.npz"))
    Xa = extract(list(meta["wav"]), Path("artifacts/features/v3_aslc.npz"))

    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    rows = []
    for name in CONFIGS:
        X = Xv[name]
        best = max(
            ((evaluate(yv[va], lr(C).fit(X[tr], yv[tr]).predict_proba(X[va])[:, 1])["macro_f1"], C)
             for C in (0.01, 0.1, 1, 10)))
        C = best[1]  # chosen on VISHGUARD val only
        res = evaluate(yv[te], lr(C).fit(X[tr], yv[tr]).predict_proba(X[te])[:, 1])
        m_all = lr(C).fit(X[tr | va], yv[tr | va])
        s_a = m_all.predict_proba(Xa[name])[:, 1]
        r_a = evaluate(ya, s_a)
        cv = cross_val_predict(lr(C), Xa[name], ya, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                               method="predict_proba")[:, 1]
        rows.append(dict(config=name, C=C, vg_test_auc=res["auc"], vg_test_f1=res["macro_f1"],
                         aslc_transfer_auc=r_a["auc"], aslc_transfer_eer=r_a["eer"],
                         aslc_pred_fraud_rate=round(float((s_a >= 0.5).mean()), 3),
                         aslc_indomain_auc=round(roc_auc_score(ya, cv), 4)))
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    out = Path("artifacts/results")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ablation_audio_v3.csv", index=False)


if __name__ == "__main__":
    main()