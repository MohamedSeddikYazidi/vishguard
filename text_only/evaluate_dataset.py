"""Test des modèles texte sur VOTRE dataset VISHGUARD (aucune donnée externe).

Même protocole que audio_only/evaluate_dataset.py : découpage recommandé par la documentation
du dataset, 70 % train / 15 % validation / 15 % test, stratifié langue × classe, graine 42.
  - le modèle apprend sur train ;
  - le seuil de décision est choisi sur validation ;
  - le score final est mesuré UNE seule fois sur test (appels jamais vus).
Fenêtre : 26 premiers mots (≈ 10 s de parole, comme l'audio).

Usage :  python evaluate_dataset.py
Sortie : outputs/vishguard_test_predictions_text.csv (scores de chaque appel de test)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, first_words, load_vishguard, words_for_seconds
from evaluate import best_threshold

sys.stdout.reconfigure(encoding="utf-8")
vg = load_vishguard()
n = words_for_seconds(vg)
texts = np.array([first_words(t, n) for t in vg.text], dtype=object)
emb = OUT / f"emb_multilingual-e5-small_vg_w{n}.npz"
if not emb.exists():
    sys.exit(f"Vecteurs e5 absents : lancez d'abord  python run_embeddings.py")
E = np.load(emb)["X"]
y = vg.label.to_numpy()
tr, va, te = ((vg.split_random == s).to_numpy() for s in ("train", "val", "test"))
print(f"Appels : train {tr.sum()} | validation {va.sum()} | test {te.sum()} · {n} premiers mots\n")

models = {
    "TF-IDF caractères": (make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                        max_features=200_000),
        LogisticRegression(max_iter=3000, C=4)), texts),
    "multilingual-e5-small": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05)), E),
}

out = vg.loc[te, ["id", "language"]].assign(vraie_classe=np.where(y[te] == 1, "vishing", "légitime"))
for name, (model, X) in models.items():
    model.fit(X[tr], y[tr])
    thr = best_threshold(y[va], model.predict_proba(X[va])[:, 1])
    p = model.predict_proba(X[te])[:, 1]
    pred = (p >= thr).astype(int)
    print(f"=== {name} (seuil choisi sur validation : {thr:.2f}) ===")
    print(f"Accuracy {accuracy_score(y[te], pred):.4f} · F1 macro {f1_score(y[te], pred, average='macro'):.4f}"
          f" · AUC {roc_auc_score(y[te], p):.4f}")
    cm = confusion_matrix(y[te], pred)
    print(pd.DataFrame(cm, index=["vrai légitime", "vrai vishing"],
                       columns=["prédit légitime", "prédit vishing"]).to_string())
    lang = vg.language.to_numpy()[te]
    print("Par langue : " + " · ".join(
        f"{l} F1 {f1_score(y[te][lang == l], pred[lang == l], average='macro'):.3f}" for l in ("en", "fr", "ar")))
    bad = out[pred != y[te]].id.tolist()
    print(f"Erreurs ({len(bad)}) : {', '.join(bad) if bad else 'aucune'}\n")
    out[f"score_{name}"] = p.round(4)
    out[f"prediction_{name}"] = np.where(pred == 1, "vishing", "légitime")

out.to_csv(OUT / "vishguard_test_predictions_text.csv", index=False)
print("Fichier écrit :", OUT / "vishguard_test_predictions_text.csv")
