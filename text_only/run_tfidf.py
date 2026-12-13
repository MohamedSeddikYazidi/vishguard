"""Étape 1 (texte) : contrôles de longueur + baselines TF-IDF.

Modèles :
- longueur seule (nb de mots, nb de caractères)  -> contrôle du raccourci
- TF-IDF caractères 2–5 + régression logistique  -> baseline officielle du dataset
- TF-IDF mots 1–2 + régression logistique         -> variante lisible (mots-clés)
Chacun sur le texte complet ET sur les 26 premiers mots (≈ 10 s de parole, comme l'audio).

Usage : python run_tfidf.py     (VISHGUARD uniquement)

Sorties : outputs/results_tfidf.csv, outputs/top_words.csv
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common import OUT, first_words, load_vishguard, words_for_seconds
from evaluate import evaluate


def length_features(texts):
    return np.array([[len(t.split()), len(t)] for t in texts], dtype=float)


MODELS = {
    "longueur seule (contrôle)": make_pipeline(FunctionTransformer(length_features), StandardScaler(),
                                               LogisticRegression()),
    "TF-IDF caractères (baseline)": make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000),
        LogisticRegression(max_iter=3000, C=4)),
    "TF-IDF mots": make_pipeline(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=3000, C=4)),
}

if __name__ == "__main__":
    vg = load_vishguard()
    n10 = words_for_seconds(vg)
    print(f"VISHGUARD {len(vg)} transcriptions · fenêtre courte = {n10} premiers mots\n")

    rows = []
    for window, n in [("texte complet", None), (f"{n10} premiers mots", n10)]:
        tv = [first_words(t, n) for t in vg.text]
        for name, model in MODELS.items():
            r, _ = evaluate(f"{name} | {window}", model, tv, vg)
            for x in r:
                x["window"] = window
            rows += r
        print()
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_tfidf.csv", index=False)

    # Mots les plus indicatifs de chaque classe (TF-IDF mots, 26 premiers mots, VISHGUARD train)
    tr = vg.split_random == "train"
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
                      LogisticRegression(max_iter=3000, C=4))
    m.fit([first_words(t, n10) for t in vg.text[tr]], vg.label[tr])
    vocab = m[0].get_feature_names_out()
    coef = m[-1].coef_[0]
    order = np.argsort(coef)
    top = pd.DataFrame({"vishing": vocab[order[::-1][:40]], "poids_vishing": coef[order[::-1][:40]].round(2),
                        "légitime": vocab[order[:40]], "poids_légitime": coef[order[:40]].round(2)})
    top.to_csv(OUT / "top_words.csv", index=False, encoding="utf-8-sig")
    print("Mots les plus « vishing » :", ", ".join(top.vishing[:20]))
    print("Mots les plus « légitimes » :", ", ".join(top["légitime"][:20]))
