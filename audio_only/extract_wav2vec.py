"""Étape 1 bis : embeddings Wav2Vec2 (encodeur audio pré-entraîné).

Chaque appel (mono 16 kHz, 10 premières secondes) passe dans Wav2Vec2 ; on garde la moyenne
et l'écart-type temporels d'une couche intermédiaire. Les couches du milieu
portent davantage d'information paralinguistique (ton, rythme, émotion) que
la dernière, plus orientée vers les phonèmes.

Usage :
    python extract_wav2vec.py                                   # wav2vec2-base (≈ 360 Mo)
    python extract_wav2vec.py facebook/wav2vec2-xls-r-300m 12   # multilingue (≈ 1,2 Go, ~3x plus lent)

Reprend automatiquement là où il s'est arrêté (fichier de cache .npz).
Sortie : outputs/wav2vec_embeddings_crop10.parquet
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from common import OUT, SR, load_audio, load_metadata, make_splits

MODEL = sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-base"
LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 6
MAX_S = 10  # même fenêtre que handcrafted_crop10 : la durée ne sert pas d'indice
CACHE = OUT / f"w2v_crop{MAX_S}_cache_{MODEL.split('/')[-1]}_L{LAYER}.npz"


@torch.inference_mode()
def embed(model, fe, path: str) -> np.ndarray:
    y = load_audio(path, max_seconds=MAX_S)
    inputs = fe(y, sampling_rate=SR, return_tensors="pt")
    h = model(inputs.input_values, output_hidden_states=True).hidden_states[LAYER][0]
    return torch.cat([h.mean(0), h.std(0)]).numpy().astype(np.float32)


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    meta = make_splits(load_metadata())
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2Model.from_pretrained(MODEL).eval()
    # Seule la couche LAYER est utilisée : inutile de calculer les suivantes.
    # On garde LAYER+1 couches pour que hidden_states[LAYER] reste identique
    # (la dernière sortie passe par une layer norm finale dans XLS-R).
    model.encoder.layers = model.encoder.layers[: LAYER + 1]

    done = dict(np.load(CACHE)) if CACHE.exists() else {}
    todo = [i for i in meta.id if i not in done]
    print(f"{MODEL} couche {LAYER} : {len(done)} déjà faits, {len(todo)} à faire")
    t = time.time()
    paths = dict(zip(meta.id, meta.path))
    for k, i in enumerate(todo, 1):
        done[i] = embed(model, fe, paths[i])
        if k % 50 == 0 or k == len(todo):
            np.savez(CACHE, **done)
            el = time.time() - t
            print(f"{k}/{len(todo)}  {el / k:.2f} s/appel  reste ≈ {el / k * (len(todo) - k) / 60:.0f} min",
                  flush=True)

    E = np.stack([done[i] for i in meta.id])
    emb = pd.DataFrame(E, columns=[f"w2v_{j}" for j in range(E.shape[1])], index=meta.index)
    df = pd.concat([meta, emb], axis=1)
    df.to_parquet(OUT / f"wav2vec_embeddings_crop{MAX_S}.parquet")
    print("OK ->", OUT / f"wav2vec_embeddings_crop{MAX_S}.parquet", df.shape)
