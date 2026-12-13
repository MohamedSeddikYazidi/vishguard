"""Robustesse du modèle audio ACTUEL (XLS-R 300m couche 12 + régression logistique), sur le PC.

Le modèle est entraîné sur train et son seuil choisi sur la validation (version normale, vecteurs déjà
calculés par extract_wav2vec.py). On l'évalue ensuite sur des versions plus difficiles des appels de
validation et de test (robustness_audio.py), calculées à partir des extraits de 15 s (data/vishguard/clips15).

Usage : python robustness_current.py [version ...]      (par défaut : sans_silences)
        python robustness_current.py --verifier         (les extraits redonnent-ils les mêmes vecteurs ?)
Sorties : outputs/results_robustness_current.csv, cache outputs/rob_xlsr300m_L12_<version>.npz
⚠ Sur le processeur : ≈ 2 à 3 s par appel, soit ≈ 30 à 45 min par version (918 appels). PC branché.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from common import CLIPS, OUT, load_clip
from robustness_audio import VARIANTS, variant

MODEL, LAYER = "facebook/wav2vec2-xls-r-300m", 12
sys.stdout.reconfigure(encoding="utf-8")


def load_encoder():
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    enc = Wav2Vec2Model.from_pretrained(MODEL).eval()
    enc.encoder.layers = enc.encoder.layers[: LAYER + 1]       # identique à extract_wav2vec.py
    return fe, enc


@torch.inference_mode()
def embed(y, fe, enc):
    h = enc(fe(y, sampling_rate=16_000, return_tensors="pt").input_values,
            output_hidden_states=True).hidden_states[LAYER][0]
    return torch.cat([h.mean(0), h.std(0)]).numpy().astype(np.float32)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, average="macro"), "auc": roc_auc_score(y, p)}


if __name__ == "__main__":
    df = pd.read_parquet(OUT / "wav2vec_embeddings_crop10.parquet")
    cols = [c for c in df.columns if c.startswith("w2v_")]
    X, y, s = df[cols].to_numpy(), df.label.to_numpy(), df.split_random.to_numpy()
    fe, enc = load_encoder()

    if "--verifier" in sys.argv:
        k = np.r_[np.flatnonzero(y == 0)[:5], np.flatnonzero(y == 1)[:5]]
        for i in k:
            v = embed(variant(load_clip(str(CLIPS / f"{df.id[i]}.flac")), "normal", df.id[i]), fe, enc)
            cos = v @ X[i] / np.linalg.norm(v) / np.linalg.norm(X[i])
            print(f"{df.id[i]:22} similarité avec le vecteur d'origine = {cos:.5f}")
        sys.exit()

    tr, va, te = s == "train", s == "val", s == "test"
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)).fit(X[tr], y[tr])
    grid = np.arange(0.05, 0.96, 0.01)
    p_va = m.predict_proba(X[va])[:, 1]
    thr = grid[np.argmax([f1_score(y[va], p_va >= t, average="macro") for t in grid])]
    idx = np.flatnonzero(va | te)
    rows = [{"version": "normal", "ensemble": part, **metrics(y[mk], m.predict_proba(X[mk])[:, 1], thr), "seuil": thr}
            for part, mk in [("validation", va), ("test", te)]]

    for name in [a for a in sys.argv[1:] if a in VARIANTS] or ["sans_silences"]:
        f = OUT / f"rob_xlsr300m_L12_{name}.npz"
        done = dict(np.load(f)) if f.exists() else {}
        t0, todo = time.time(), [i for i in idx if df.id[i] not in done]
        for n, i in enumerate(todo, 1):
            done[df.id[i]] = embed(variant(load_clip(str(CLIPS / f"{df.id[i]}.flac")), name, df.id[i]), fe, enc)
            if n % 50 == 0 or n == len(todo):
                np.savez(f, **done)
                el = time.time() - t0
                print(f"{name} : {n}/{len(todo)} · {el / n:.1f} s/appel · reste ≈ {el / n * (len(todo) - n) / 60:.0f} min",
                      flush=True)
        Xv = np.stack([done[df.id[i]] for i in idx])
        pos = {i: j for j, i in enumerate(idx)}
        for part, mk in [("validation", va), ("test", te)]:
            p = m.predict_proba(Xv[[pos[i] for i in np.flatnonzero(mk)]])[:, 1]
            rows.append({"version": name, "ensemble": part, **metrics(y[mk], p, thr), "seuil": thr})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "results_robustness_current.csv", index=False)
    print(f"\nModèle actuel (XLS-R 300m couche 12, seuil {thr:.2f} choisi sur la validation) :")
    print(out.pivot(index="version", columns="ensemble", values="f1").round(3).to_string())
