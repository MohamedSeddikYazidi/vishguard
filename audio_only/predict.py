"""Prédiction « audio seul » sur un ou plusieurs fichiers WAV.

Usage :
    python predict.py appel.wav [autre.wav ...]
    python predict.py dossier/            # tous les .wav du dossier

Affiche, pour chaque appel, le score de vishing (0 à 1) et la décision.
Seules les 10 premières secondes sont utilisées (comme à l'entraînement).
⚠ Modèle entraîné uniquement sur VISHGUARD (voix de synthèse) : les scores sur des
enregistrements très différents (micro, voix réelles) peuvent avoir un seuil décalé.
"""
import sys
from pathlib import Path

import joblib
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from common import OUT, SR, load_audio

THRESHOLD = 0.5


def load():
    bundle = joblib.load(OUT / "model_audio_xlsr.joblib")
    fe = AutoFeatureExtractor.from_pretrained(bundle["encoder"])
    enc = Wav2Vec2Model.from_pretrained(bundle["encoder"]).eval()
    enc.encoder.layers = enc.encoder.layers[: bundle["layer"] + 1]
    return bundle, fe, enc


@torch.inference_mode()
def score(path, bundle, fe, enc) -> float:
    y = load_audio(str(path), max_seconds=bundle["max_seconds"])
    if not y.any():
        print(f"⚠ {Path(path).name} : audio silencieux (micro coupé ?) → score sans signification")
    h = enc(fe(y, sampling_rate=SR, return_tensors="pt").input_values,
            output_hidden_states=True).hidden_states[bundle["layer"]][0]
    v = torch.cat([h.mean(0), h.std(0)]).numpy()[None]
    return float(bundle["pipeline"].predict_proba(v)[0, 1])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    files = []
    for a in sys.argv[1:]:
        p = Path(a)
        files += sorted(p.glob("*.wav")) if p.is_dir() else [p]
    bundle, fe, enc = load()
    print(f"Modèle : {bundle['encoder']} couche {bundle['layer']}, entraîné sur {bundle['trained_on']}\n")
    for f in files:
        s = score(f, bundle, fe, enc)
        print(f"{f.name:40} score={s:.3f}  ->  {'VISHING' if s >= THRESHOLD else 'légitime'}")
