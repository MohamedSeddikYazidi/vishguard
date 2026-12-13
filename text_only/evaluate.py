"""Protocole d'évaluation commun à tous les modèles texte (identique à la branche audio).

Pour un modèle (pipeline sklearn) et des entrées X (textes ou vecteurs), sur VISHGUARD uniquement :
deux découpages (split_random = protocole officiel 70/15/15, split_lot = lots entiers en test) ;
apprentissage sur train, seuil choisi sur la validation, mesure sur le test (global et par langue).
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p >= t, average="macro") for t in grid])])


def metrics(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def evaluate(name: str, model, Xv, vg: pd.DataFrame, verbose=True) -> tuple[list[dict], dict]:
    """Retourne (lignes de résultats, scores de test par id pour la fusion future)."""
    Xv = np.asarray(Xv, dtype=object) if isinstance(Xv[0], str) else np.asarray(Xv)
    yv = vg.label.to_numpy()
    rows, test_scores = [], {}

    for split in ["split_random", "split_lot"]:
        tr, va, te = (vg[split].to_numpy() == s for s in ("train", "val", "test"))
        m = clone(model).fit(Xv[tr], yv[tr])
        thr = best_threshold(yv[va], m.predict_proba(Xv[va])[:, 1])
        p = m.predict_proba(Xv[te])[:, 1]
        r = {"model": name, "eval": f"VISHGUARD {split}", **metrics(yv[te], p, thr)}
        for lang in ["en", "fr", "ar"]:
            k = vg.language.to_numpy()[te] == lang
            r[f"f1_{lang}"] = metrics(yv[te][k], p[k], thr)["f1"]
        rows.append(r)
        test_scores[split] = dict(zip(vg.id.to_numpy()[te], p))

    if verbose:
        for r in rows:
            print(f"{name:34} {r['eval']:38} F1={r['f1']:.3f} AUC={r['auc']:.3f}", flush=True)
    return rows, test_scores
