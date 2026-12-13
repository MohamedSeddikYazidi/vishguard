"""Deep Learning (1/2) : encodeurs Transformers multilingues plus grands, gelés + régression logistique.

Compare, sur VISHGUARD uniquement et sur les tests de robustesse (robustness.py) :
- TF-IDF caractères (baseline officielle) ;
- multilingual-e5-small  (118 M paramètres, 384 dimensions) – modèle actuel ;
- multilingual-e5-base   (278 M paramètres, 768 dimensions) ;
- multilingual-e5-large  (560 M paramètres, 1 024 dimensions).

Protocole identique au reste du projet : entraînement sur train (version normale, 26 premiers mots),
seuil choisi sur la validation (version normale), mesure sur le test dans chaque version.

Usage : python run_frozen.py [modèle ...]      (par défaut : les trois e5 + TF-IDF)
Sorties : outputs/results_frozen.csv, outputs/emb_<modèle>_rob_<version>.npz (cache)
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from common import OUT, load_vishguard
from evaluate import best_threshold, metrics
from robustness import VARIANTS, variant_texts

DEFAULT = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-large"]
SPLITS = ["split_random", "split_lot"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU sur Google Colab, sinon processeur


@torch.inference_mode()
def encode(texts, tok, model, prefix, bs=32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        b = tok([prefix + t for t in texts[i:i + bs]], padding=True, truncation=True,
                max_length=128, return_tensors="pt").to(DEVICE)
        h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy())
    return np.vstack(out)


def robustness_eval(name, kind, make_model, X_by_variant, vg) -> list[dict]:
    """X_by_variant[v] = entrées (textes ou vecteurs) de tout le corpus dans la version v."""
    y, rows = vg.label.to_numpy(), []
    for split in SPLITS:
        tr, va, te = (vg[split].to_numpy() == s for s in ("train", "val", "test"))
        Xn = X_by_variant["normal"]
        m = make_model().fit(Xn[tr], y[tr])
        thr = best_threshold(y[va], m.predict_proba(Xn[va])[:, 1])
        for v, X in X_by_variant.items():
            r = {"model": name, "type": kind, "split": split, "version": v,
                 **metrics(y[te], m.predict_proba(X[te])[:, 1], thr), "seuil": thr}
            rows.append(r)
            print(f"{name:26} {split:13} {v:22} F1={r['f1']:.3f} AUC={r['auc']:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    models = sys.argv[1:] or DEFAULT
    vg = load_vishguard()
    texts = {v: variant_texts(vg, v) for v in VARIANTS}
    rows = []

    # Baseline : TF-IDF caractères
    tfidf = lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                  sublinear_tf=True), LogisticRegression(max_iter=3000, C=4))
    rows += robustness_eval("TF-IDF caractères", "classique", tfidf,
                            {v: np.asarray(t, dtype=object) for v, t in texts.items()}, vg)

    for name in models:
        tag = name.split("/")[-1]
        prefix = "query: " if "e5" in name else ""
        tok = model = None
        X = {}
        for v, t in texts.items():
            f = OUT / f"emb_{tag}_rob_{v}.npz"
            if not f.exists():
                if model is None:
                    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(DEVICE).eval()
                t0 = time.time()
                np.savez(f, X=encode(t, tok, model, prefix))
                print(f"  {tag} {v} encodé en {time.time() - t0:.0f} s", flush=True)
            X[v] = np.load(f)["X"]
        clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05))
        rows += robustness_eval(tag + " (gelé)", "Transformer gelé", clf, X, vg)
        del model

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "results_frozen.csv", index=False)
    print("\nF1 macro, découpage aléatoire :")
    print(out[out.split == "split_random"].pivot(index="model", columns="version", values="f1").round(3)
          [list(VARIANTS)].to_string())
    print(f"\nOK -> {OUT / 'results_frozen.csv'}")
