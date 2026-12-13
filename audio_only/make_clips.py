"""Prépare les données audio pour l'entraînement sur GPU Kaggle (le dataset original reste sur le PC).

Pour chaque appel VISHGUARD : 15 premières secondes, mono 16 kHz, amplitude normalisée, en FLAC
(compression sans perte). 15 s au lieu de 10 : les versions « décalé » (secondes 3 → 13) et
« sans silences » ont besoin d'un peu de son après les 10 premières secondes.

Sorties : data/vishguard/clips15/<id>.flac, data/vishguard/splits_audio.csv
Usage : python make_clips.py
"""
import time

import numpy as np
import soundfile as sf

from common import CLIPS, SPLITS_AUDIO, fingerprint, load_audio, load_metadata, make_splits

if __name__ == "__main__":
    meta = make_splits(load_metadata())
    CLIPS.mkdir(exist_ok=True)
    t = time.time()
    for k, (i, p) in enumerate(zip(meta.id, meta.path), 1):
        f = CLIPS / f"{i}.flac"
        if not f.exists():
            y = load_audio(p, max_seconds=15) * 0.99
            sf.write(f, y.astype(np.float32), 16_000, subtype="PCM_16")
        if k % 300 == 0:
            print(f"{k}/{len(meta)}  {time.time() - t:.0f} s", flush=True)
    meta.drop(columns="path").to_csv(SPLITS_AUDIO, index=False)
    for s in ["split_random", "split_lot"]:
        print(s, {p: fingerprint(meta.id[meta[s] == p]) for p in ["train", "val", "test"]})
    print("OK ->", CLIPS, SPLITS_AUDIO)
