"""Tester le modèle « texte seul » sur votre propre texte.

Usage :
    python predict_text.py "Bonjour, je suis l'agent de votre banque, votre compte est bloqué"
    python predict_text.py appel.txt [autre.txt ...]
    python predict_text.py dossier/               # tous les .txt du dossier
    python predict_text.py                        # mode interactif : tapez une phrase, Entrée

Deux modèles donnent chacun un score de vishing (0 à 1) :
  - TF-IDF caractères (baseline officielle)
  - multilingual-e5-small (encodeur multilingue)
Seuls les 26 premiers mots sont utilisés (≈ 10 s de parole), comme à l'entraînement.

Au premier lancement, les modèles finaux sont entraînés uniquement sur VISHGUARD
(3 059 transcriptions, aucune donnée externe) puis sauvegardés dans outputs/model_text.joblib.
⚠ Entraîné sur des scripts synthétiques : sur du texte très différent, le seuil peut être décalé.

XLM-RoBERTa fine-tuné (Kaggle) n'est PAS le modèle final : excellent sur VISHGUARD, il rate nos propres
phrases de vishing qui commencent par « Bonjour / Hello / مرحبا » (raccourci de style du dataset).
Pour l'essayer quand même : python predict_finetuned.py "phrase".
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from common import OUT, clean, first_words

E5 = "intfloat/multilingual-e5-small"
N_WORDS = 26
THRESHOLD = 0.5
MODEL_FILE = OUT / "model_text.joblib"


@torch.inference_mode()
def encode(texts, tok, model):
    batch = tok(["query: " + t for t in texts], padding=True, truncation=True,
                max_length=256, return_tensors="pt")
    h = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    v = (h * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(v, dim=-1).numpy()


def train():
    from common import load_vishguard
    print("Premier lancement : entraînement des modèles finaux sur VISHGUARD (≈ 1 min)…")
    vg = load_vishguard()
    texts = [first_words(t, N_WORDS) for t in vg.text]
    y = vg.label.to_numpy()

    tfidf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                        max_features=200_000),
        LogisticRegression(max_iter=3000, C=4))
    tfidf.fit(texts, y)

    # Vecteurs e5 déjà calculés par run_embeddings.py (sinon on les calcule)
    fv = OUT / f"emb_{E5.split('/')[-1]}_vg_w{N_WORDS}.npz"
    if fv.exists():
        X = np.load(fv)["X"]
    else:
        tok, enc = AutoTokenizer.from_pretrained(E5), AutoModel.from_pretrained(E5).eval()
        X = np.vstack([encode(texts[i:i + 32], tok, enc) for i in range(0, len(texts), 32)])
    e5 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05))
    e5.fit(X, y)

    bundle = {"tfidf": tfidf, "e5": e5, "encoder": E5, "n_words": N_WORDS,
              "trained_on": f"VISHGUARD uniquement ({len(vg)} transcriptions)"}
    joblib.dump(bundle, MODEL_FILE)
    print("OK ->", MODEL_FILE, "\n")
    return bundle


def read_inputs(args):
    items = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            items += [(f.name, f.read_text(encoding="utf-8")) for f in sorted(p.glob("*.txt"))]
        elif p.suffix == ".txt" and p.exists():
            items.append((p.name, p.read_text(encoding="utf-8")))
        else:
            items.append((a[:40] + ("…" if len(a) > 40 else ""), a))
    return items


def predict(items, bundle, tok, enc):
    texts = [first_words(clean(t), bundle["n_words"]) for _, t in items]
    p_tfidf = bundle["tfidf"].predict_proba(texts)[:, 1]
    p_e5 = bundle["e5"].predict_proba(encode(texts, tok, enc))[:, 1]
    for (name, _), a, b in zip(items, p_tfidf, p_e5):
        avg = (a + b) / 2
        print(f"{name:42} TF-IDF={a:.3f}  e5={b:.3f}  ->  "
              f"{'VISHING' if avg >= THRESHOLD else 'légitime'} (moyenne {avg:.3f})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bundle = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else train()
    tok, enc = AutoTokenizer.from_pretrained(bundle["encoder"]), AutoModel.from_pretrained(bundle["encoder"]).eval()
    print(f"Modèles entraînés sur {bundle['trained_on']} · {bundle['n_words']} premiers mots\n")
    if len(sys.argv) > 1:
        predict(read_inputs(sys.argv[1:]), bundle, tok, enc)
    else:
        print("Tapez une phrase puis Entrée (ligne vide pour quitter).")
        while (line := input("> ").strip()):
            predict([(line[:40], line)], bundle, tok, enc)
