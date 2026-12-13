"""Étape 3 (texte) : transfert entre langues (question de recherche n°3).

« Leave-one-language-out » sur VISHGUARD : on entraîne sur deux langues (train du
split_random) et on teste sur la troisième langue (test du split_random), jamais vue.
TF-IDF ne partage presque aucun mot entre langues ; un encodeur multilingue (e5) projette
les trois langues dans le même espace : il devrait mieux transférer.

Sortie : outputs/results_cross_lingual.csv
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, first_words, load_vishguard, words_for_seconds
from evaluate import metrics

if __name__ == "__main__":
    vg = load_vishguard()
    n10 = words_for_seconds(vg)
    y, lang = vg.label.to_numpy(), vg.language.to_numpy()
    tr_all, te_all = (vg.split_random == "train").to_numpy(), (vg.split_random == "test").to_numpy()

    rows = []
    for window, n, key in [("texte complet", None, "full"), (f"{n10} premiers mots", n10, f"w{n10}")]:
        texts = np.array([first_words(t, n) for t in vg.text], dtype=object)
        emb = np.load(OUT / f"emb_multilingual-e5-small_vg_{key}.npz")["X"]
        models = {
            "TF-IDF caractères": (make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                                sublinear_tf=True), LogisticRegression(max_iter=3000, C=4)), texts),
            "TF-IDF mots": (make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                          LogisticRegression(max_iter=3000, C=4)), texts),
            "multilingual-e5-small": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05)), emb),
        }
        for target in ["en", "fr", "ar"]:
            tr = tr_all & (lang != target)
            te = te_all & (lang == target)
            for name, (m, X) in models.items():
                m.fit(X[tr], y[tr])
                r = metrics(y[te], m.predict_proba(X[te])[:, 1])
                rows.append({"window": window, "model": name, "langue_test": target, **r})
                print(f"{window:18} {name:22} train={'+'.join(l for l in ['en','fr','ar'] if l != target):6} "
                      f"test={target}  F1={r['f1']:.3f} AUC={r['auc']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_cross_lingual.csv", index=False)
    print("\nAUC moyenne sur les 3 langues cibles :")
    print(res.groupby(["window", "model"]).auc.mean().round(3).unstack(0))
