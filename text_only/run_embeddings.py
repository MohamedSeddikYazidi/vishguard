"""Étape 2 (texte) : encodeur multilingue pré-entraîné + régression logistique.

Chaque transcription est encodée en un vecteur (moyenne des tokens, normalisé), puis une
régression logistique est entraînée dessus (« linear probing », comme XLS-R pour l'audio).

Usage :
    python run_embeddings.py                                  # intfloat/multilingual-e5-small (VISHGUARD)
    python run_embeddings.py intfloat/multilingual-e5-base    # plus gros (≈ 1,1 Go, initialisé depuis XLM-R base)
    python run_embeddings.py xlm-roberta-base                 # XLM-R brut, sans entraînement « phrases »

Sorties : outputs/emb_<modèle>_<fenêtre>.npz (cache), outputs/results_emb_<modèle>.csv,
          outputs/test_scores_<modèle>.csv (scores de test par appel, pour la fusion)
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from common import OUT, first_words, load_vishguard, words_for_seconds
from evaluate import evaluate

MODEL = sys.argv[1] if len(sys.argv) > 1 else "intfloat/multilingual-e5-small"
TAG = MODEL.split("/")[-1]
PREFIX = "query: " if "e5" in MODEL else ""  # convention des modèles e5


@torch.inference_mode()
def encode(texts, tok, model, bs=32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        batch = tok([PREFIX + t for t in texts[i:i + bs]], padding=True, truncation=True,
                    max_length=256, return_tensors="pt")
        h = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out)


def cached(name, texts, tok, model):
    f = OUT / f"emb_{TAG}_{name}.npz"
    if f.exists():
        return np.load(f)["X"]
    t = time.time()
    X = encode(texts, tok, model)
    np.savez(f, X=X)
    print(f"  encodé {name} : {X.shape} en {time.time() - t:.0f} s", flush=True)
    return X


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    vg = load_vishguard()
    n10 = words_for_seconds(vg)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05))

    rows, scores = [], []
    for window, n, key in [("texte complet", None, "full"), (f"{n10} premiers mots", n10, f"w{n10}")]:
        Xv = cached(f"vg_{key}", [first_words(t, n) for t in vg.text], tok, model)
        r, s = evaluate(f"{TAG} | {window}", clf, Xv, vg)
        for x in r:
            x["window"] = window
        rows += r
        for split, d in s.items():
            scores += [{"id": i, "split": split, "window": window, "score_text": p} for i, p in d.items()]
        print()
    pd.DataFrame(rows).to_csv(OUT / f"results_emb_{TAG}.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / f"test_scores_{TAG}.csv", index=False)
    print("OK ->", OUT / f"results_emb_{TAG}.csv")
