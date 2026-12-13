"""Étape 2 : entraînement + évaluation des modèles « audio seul ».

Usage :
    python train_eval.py handcrafted   # MFCC / prosodie (extract_handcrafted.py)
    python train_eval.py handcrafted_crop10   # idem sur les 10 premières secondes
    python train_eval.py wav2vec_crop10       # embeddings Wav2Vec2 (extract_wav2vec.py)

Pour chaque jeu de caractéristiques × classifieur × protocole de découpage,
le modèle est entraîné sur « train », le seuil de décision est choisi sur « val »
(meilleur F1), puis on rapporte accuracy, F1 macro et AUC sur « test »,
globalement et par langue.

Sorties : outputs/results_<source>.csv, outputs/test_predictions_<source>.csv
          et les figures dans outputs/figures/.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import OUT, SEED

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
META = {"id", "path", "label", "language", "lot", "duration", "split_random", "split_lot"}
PROSODY = ["f0_mean", "f0_std", "f0_range", "f0_slope", "voiced_ratio", "silence_ratio",
           "n_pauses_per_min", "pause_mean_s", "pause_max_s", "onset_rate",
           "rms0_mean", "rms0_std", "dur_s"]


def feature_sets(df: pd.DataFrame, source: str) -> dict[str, list[str]]:
    cols = [c for c in df.columns if c not in META and not c.startswith("audit_")]
    if source.startswith("wav2vec"):
        return {"wav2vec2": [c for c in cols if c.startswith("w2v_")]}
    mfcc = [c for c in cols if c.startswith("mfcc")]
    sets = {"durée seule (contrôle)": ["dur_s"]} if "crop" not in source else {}
    return sets | {
        "mfcc (baseline officielle)": mfcc,
        "prosodie seule": PROSODY,
        "mfcc+deltas+spectre+prosodie": cols,
        # Sans durée ni moyennes de deltas : ces deux familles captent surtout des
        # artefacts de génération / mixage du corpus synthétique, pas l'intention.
        "propre (sans artefacts)": [c for c in cols if c != "dur_s" and not (
            c.startswith(("dmfcc", "ddmfcc")) and c.endswith("_mean"))],
    }


def classifiers() -> dict:
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5)),
        "random_forest": RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.5, random_state=SEED,
                                 eval_metric="logloss"),
    }


def best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p >= t, average="macro") for t in grid])])


def metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def leakage_audit(df: pd.DataFrame) -> None:
    """Le format d'origine du fichier (fréquence, canaux) prédit-il la classe ?
    Si oui, un modèle audio pourrait apprendre l'artefact au lieu du vishing."""
    if "audit_orig_sr" not in df:
        return
    print("\n=== Audit de fuite : format d'origine vs classe ===")
    tab = pd.crosstab([df.audit_orig_sr, df.audit_orig_channels], df.label.map({0: "légitime", 1: "vishing"}))
    print(tab)
    X = pd.get_dummies(df[["audit_orig_sr", "audit_orig_channels"]].astype(str))
    tr, te = df.split_random == "train", df.split_random == "test"
    clf = LogisticRegression(max_iter=1000).fit(X[tr], df.label[tr])
    auc = roc_auc_score(df.label[te], clf.predict_proba(X[te])[:, 1])
    print(f"AUC en utilisant SEULEMENT le format du fichier : {auc:.3f} "
          f"({'fuite possible !' if auc > 0.6 else 'pas de fuite notable'})")
    tab.to_csv(OUT / "audit_format_vs_label.csv")


def plot_importance(model, cols, name):
    if not hasattr(model, "feature_importances_"):
        return
    imp = pd.Series(model.feature_importances_, index=cols).nlargest(20)[::-1]
    plt.figure(figsize=(7, 6))
    imp.plot.barh(color="#4C72B0")
    plt.title(f"Top 20 caractéristiques – {name}")
    plt.tight_layout()
    plt.savefig(FIG / f"importance_{name}.png", dpi=130)
    plt.close()


def main(source: str):
    suffix = source.split("_", 1)[1] if "_" in source else ""
    base = "handcrafted_features" if source.startswith("handcrafted") else "wav2vec_embeddings"
    path = OUT / (f"{base}_{suffix}.parquet" if suffix else f"{base}.parquet")
    df = pd.read_parquet(path).reset_index(drop=True)
    print(f"{len(df)} appels, source = {source}")
    leakage_audit(df)

    rows, preds = [], []
    for split in ["split_random", "split_lot"]:
        tr, va, te = (df[split] == s for s in ("train", "val", "test"))
        for fs_name, cols in feature_sets(df, source).items():
            X = df[cols].astype(float).fillna(0).to_numpy()
            y = df["label"].to_numpy()
            for clf_name, clf in classifiers().items():
                clf.fit(X[tr], y[tr])
                p_va = clf.predict_proba(X[va])[:, 1]
                p_te = clf.predict_proba(X[te])[:, 1]
                thr = best_threshold(y[va], p_va)
                row = {"split": split, "features": fs_name, "n_features": len(cols),
                       "classifier": clf_name, "threshold": thr,
                       **{f"val_{k}": v for k, v in metrics(y[va], p_va, thr).items()},
                       **{f"test_{k}": v for k, v in metrics(y[te], p_te, thr).items()}}
                for lang in ["en", "fr", "ar"]:
                    m = (df.language[te] == lang).to_numpy()
                    row[f"test_f1_{lang}"] = metrics(y[te][m], p_te[m], thr)["f1_macro"]
                rows.append(row)
                print(f"[{split:12}] {fs_name:30} {clf_name:13} "
                      f"test F1={row['test_f1_macro']:.3f} AUC={row['test_auc']:.3f}")
                preds.append(pd.DataFrame({"id": df.id[te], "split": split, "features": fs_name,
                                           "classifier": clf_name, "label": y[te], "score": p_te,
                                           "pred": (p_te >= thr).astype(int)}))
                if split == "split_random" and clf_name == "xgboost":
                    tag = f"{source}_{fs_name.split()[0]}"
                    plot_importance(clf, cols, tag)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"results_{source}.csv", index=False)
    pd.concat(preds).to_csv(OUT / f"test_predictions_{source}.csv", index=False)

    # Matrice de confusion du meilleur modèle (protocole officiel, choisi sur la validation)
    best = res[res.split == "split_random"].sort_values("val_f1_macro").iloc[-1]
    bp = pd.concat(preds)
    bp = bp[(bp.split == "split_random") & (bp.features == best.features) & (bp.classifier == best.classifier)]
    ConfusionMatrixDisplay.from_predictions(bp.label, bp.pred, display_labels=["légitime", "vishing"],
                                            cmap="Blues", colorbar=False)
    plt.title(f"{best.features} / {best.classifier}")
    plt.tight_layout()
    plt.savefig(FIG / f"confusion_{source}_best.png", dpi=130)
    plt.close()

    show = ["split", "features", "classifier", "test_accuracy", "test_f1_macro", "test_auc",
            "test_f1_en", "test_f1_fr", "test_f1_ar"]
    print("\n" + res[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "handcrafted")
