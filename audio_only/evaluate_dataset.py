"""Test du modèle audio (XLS-R 300m + régression logistique) sur VOTRE dataset VISHGUARD.

Découpage = protocole recommandé par la documentation du dataset
(documentation/baselines/README_baselines.md) : 70 % train / 15 % validation / 15 % test,
stratifié langue × classe, graine 42.

- le modèle apprend sur train ;
- le seuil de décision est choisi sur validation ;
- le score final est mesuré UNE seule fois sur test (appels jamais vus).

Usage :  python evaluate_dataset.py
Sorties : outputs/vishguard_splits.csv (qui est dans train / validation / test)
          outputs/vishguard_test_predictions.csv (score de chaque appel de test)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, SEED

df = pd.read_parquet(OUT / "wav2vec_embeddings_crop10.parquet")
X = df[[c for c in df.columns if c.startswith("w2v_")]].to_numpy()
y = df["label"].to_numpy()
split = df["split_random"].to_numpy()

# Fichier de découpage au format du dataset (baseline_splits_schema.csv)
(df[["id", "split_random", "language", "label"]]
   .rename(columns={"split_random": "split"})
   .assign(split=lambda d: d["split"].replace({"val": "validation"}),
           label=lambda d: d["label"].map({1: "fraudulent", 0: "legitimate"}))
   .to_csv(OUT / "vishguard_splits.csv", index=False))

tr, va, te = split == "train", split == "val", split == "test"
print(f"Appels : train {tr.sum()} | validation {va.sum()} | test {te.sum()}")

model = make_pipeline(StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000, random_state=SEED))
model.fit(X[tr], y[tr])

# Seuil choisi sur la validation (jamais sur le test)
p_va = model.predict_proba(X[va])[:, 1]
grid = np.arange(0.05, 0.96, 0.01)
thr = grid[np.argmax([f1_score(y[va], p_va >= t, average="macro") for t in grid])]

p_te = model.predict_proba(X[te])[:, 1]
pred = (p_te >= thr).astype(int)

print(f"\nSeuil (choisi sur validation) : {thr:.2f}")
print("\n=== RÉSULTATS SUR LE TEST ===")
print(f"Accuracy : {accuracy_score(y[te], pred):.4f}")
print(f"F1 macro : {f1_score(y[te], pred, average='macro'):.4f}")
print(f"AUC      : {roc_auc_score(y[te], p_te):.4f}")

cm = confusion_matrix(y[te], pred)
print("\nMatrice de confusion (lignes = vraie classe) :")
print(pd.DataFrame(cm, index=["vrai légitime", "vrai vishing"],
                   columns=["prédit légitime", "prédit vishing"]).to_string())

print("\nDétail par classe :")
print(classification_report(y[te], pred, target_names=["légitime", "vishing"], digits=4))

print("Par langue :")
lang = df["language"].to_numpy()[te]
for l in sorted(set(lang)):
    m = lang == l
    print(f"  {l} : {m.sum():3d} appels | accuracy {accuracy_score(y[te][m], pred[m]):.4f}"
          f" | F1 {f1_score(y[te][m], pred[m], average='macro'):.4f}")

res = df.loc[te, ["id", "language"]].assign(
    vraie_classe=np.where(y[te] == 1, "vishing", "légitime"),
    score=p_te.round(4),
    prediction=np.where(pred == 1, "vishing", "légitime"))
res["correct"] = res["vraie_classe"] == res["prediction"]
res.to_csv(OUT / "vishguard_test_predictions.csv", index=False)

err = res[~res["correct"]]
print(f"\nErreurs : {len(err)} sur {len(res)}")
if len(err):
    print(err.to_string(index=False))
print(f"\nFichiers écrits : {OUT / 'vishguard_splits.csv'}\n"
      f"                  {OUT / 'vishguard_test_predictions.csv'}")
