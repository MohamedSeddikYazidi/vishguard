"""Étape 5 : modèle audio final (XLS-R couche 12 + régression logistique).

Entraîné UNIQUEMENT sur notre dataset VISHGUARD (les 3 059 appels), sans aucune donnée
externe. Les performances de ce modèle sont mesurées par evaluate_dataset.py
(protocole officiel 70/15/15 : 453 / 459 appels de test bien classés).

Sortie : outputs/model_audio_xlsr.joblib (pipeline sklearn + infos sur l'encodeur)
"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT

ENCODER, LAYER = "facebook/wav2vec2-xls-r-300m", 12

if __name__ == "__main__":
    vg = pd.read_parquet(OUT / "wav2vec_embeddings_crop10.parquet")
    cols = [c for c in vg.columns if c.startswith("w2v_")]
    X, y = vg[cols].to_numpy(), vg.label.to_numpy()

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.01))
    model.fit(X, y)
    joblib.dump({"pipeline": model, "encoder": ENCODER, "layer": LAYER, "max_seconds": 10,
                 "trained_on": f"VISHGUARD uniquement ({len(vg)} appels)"},
                OUT / "model_audio_xlsr.joblib")
    print("OK ->", OUT / "model_audio_xlsr.joblib", f"({len(y)} appels VISHGUARD)")
