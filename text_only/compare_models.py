"""Comparaison finale des modèles texte sur VISHGUARD, SANS utiliser le test pour classer les modèles.

Modèles : TF-IDF caractères, multilingual-e5 small / base / large gelés (+ régression logistique),
XLM-RoBERTa fine-tuné sur Kaggle, avec et sans augmentation.

Protocole (découpage officiel split_random, identique pour tous) :
1. Chaque modèle est entraîné sur train (version normale) ; son seuil est choisi sur la validation (version normale).
2. On construit les 4 versions (normal, sans_ouverture, bruit, sans_ouverture+bruit) des appels de VALIDATION
   et on mesure chaque modèle dessus → c'est la seule base du choix.
3. Règle de choix fixée à l'avance : F1 macro moyen sur les 4 versions de validation (arrondi à 3 décimales),
   puis le pire F1 des 4 versions, puis le modèle le plus léger.
4. Le test (4 versions, déjà calculé par run_frozen.py et sur Kaggle) est seulement rapporté, après le classement.

Résultat : XLM-R fine-tuné + augmentation est le meilleur sur la validation, mais il n'est PAS retenu
comme modèle final : test_phrases.py montre qu'il rate nos propres phrases de vishing commençant par
« Bonjour / Hello / مرحبا » (raccourci de style du dataset, invisible dans la validation).
Le modèle final reste TF-IDF + multilingual-e5-small (predict_text.py).

Usage : python compare_models.py
Sorties : outputs/results_validation_robustesse.csv, outputs/comparaison_finale.csv,
          outputs/figures/texte_comparaison_modeles.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, load_vishguard
from evaluate import best_threshold, metrics
from robustness import VARIANTS, variant_texts

sys.stdout.reconfigure(encoding="utf-8")
SPLIT = "split_random"
FIG = OUT / "figures"
# (nom affiché, nom dans les CSV de test, rang de légèreté : 0 = le plus léger)
MODELS = [
    ("TF-IDF caractères", "TF-IDF caractères", 0),
    ("e5-small gelé", "multilingual-e5-small (gelé)", 1),
    ("e5-base gelé", "multilingual-e5-base (gelé)", 2),
    ("e5-large gelé", "multilingual-e5-large (gelé)", 5),
    ("XLM-R fine-tuné", "xlm-roberta-base (fine-tuné)", 3),
    ("XLM-R fine-tuné + augm.", "xlm-roberta-base (fine-tuné + augmentation)", 4),
]
COLORS = dict(zip(VARIANTS, ["#257de0", "#f47230", "#00b894", "#6a4ce2"]))
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def val_frozen(vg, y, tr, va):
    """Scores de validation (4 versions) des modèles gelés ; entraînement et seuil sur la version normale."""
    texts = {v: np.asarray(variant_texts(vg, v), dtype=object) for v in VARIANTS}
    out = {}
    tfidf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                          LogisticRegression(max_iter=3000, C=4))
    feats = {"TF-IDF caractères": (tfidf, texts)}
    for tag in ["small", "base", "large"]:
        X = {v: np.load(OUT / f"emb_multilingual-e5-{tag}_rob_{v}.npz")["X"] for v in VARIANTS}
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05))
        feats[f"e5-{tag} gelé"] = (clf, X)
    for name, (m, X) in feats.items():
        m.fit(X["normal"][tr], y[tr])
        thr = best_threshold(y[va], m.predict_proba(X["normal"][va])[:, 1])
        out[name] = ({v: m.predict_proba(X[v][va])[:, 1] for v in VARIANTS}, thr)
        print(f"  {name} : seuil {thr:.2f}", flush=True)
    return out


def val_finetuned(vg, va):
    """Scores de validation des checkpoints Kaggle (calculés sur le processeur, mis en cache)."""
    from predict_finetuned import load, scores
    out, ids = {}, vg.id.to_numpy()[va]
    for name, tag in [("XLM-R fine-tuné", "xlm-roberta-base"), ("XLM-R fine-tuné + augm.", "xlm-roberta-base_aug")]:
        ckpt, cache = OUT / f"checkpoint_{tag}", OUT / f"val_scores_finetune_{tag}.csv"
        cfg, tok, model = load(ckpt)
        assert cfg["split"] == SPLIT
        if cache.exists():
            df = pd.read_csv(cache).set_index("id").loc[ids]
        else:
            df = pd.DataFrame({"id": ids})
            for v in VARIANTS:
                t = variant_texts(vg, v)
                df[f"score_{v}"] = scores([t[i] for i in np.flatnonzero(va)], cfg, tok, model)
                print(f"  {name} : validation {v} calculée", flush=True)
            df.to_csv(cache, index=False)
            df = df.set_index("id")
        out[name] = ({v: df[f"score_{v}"].to_numpy() for v in VARIANTS}, cfg["threshold_from_validation"])
        print(f"  {name} : seuil {cfg['threshold_from_validation']:.2f} (choisi sur la validation à Kaggle)")
    return out


def figure(val, test, chosen):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    names = [m[0] for m in MODELS][::-1]
    off = dict(zip(VARIANTS, [0.24, 0.08, -0.08, -0.24]))
    for ax, df, title in [(axes[0], val, "Validation : sert à CLASSER"), (axes[1], test, "Test : mesuré une fois, pour annoncer")]:
        for i, n in enumerate(names):
            if n == chosen:
                ax.axhspan(i - 0.42, i + 0.42, color="#fdf1d8", zorder=0)
            for v in VARIANTS:
                f1 = df.loc[n, v]
                ax.plot([0.95, f1], [i + off[v]] * 2, color=GRID, lw=1, zorder=1)
                ax.scatter(f1, i + off[v], s=46, color=COLORS[v], edgecolor="white", lw=1.5, zorder=3,
                           label=v if i == 0 else None)
        ax.set_xlim(0.95, 1.003)
        ax.set_yticks(range(len(names)), names)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_xlabel("F1 macro (axe zoomé : 0,95 → 1,00)")
        ax.set_title(title, loc="left", color=TXT, fontsize=12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=10, frameon=False,
               title="version des appels  (bande jaune = meilleur sur la validation)", title_fontsize=10)
    fig.suptitle("Branche texte : comparaison des modèles sur VISHGUARD (découpage aléatoire officiel)",
                 x=0.01, ha="left", color=TXT, fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "texte_comparaison_modeles.png", dpi=160)


if __name__ == "__main__":
    vg = load_vishguard()
    y = vg.label.to_numpy()
    tr, va, te = (vg[SPLIT].to_numpy() == s for s in ("train", "val", "test"))
    assert not (va & te).any() and not (tr & te).any()

    print("1) Scores sur les 4 versions de la VALIDATION")
    val_scores = {**val_frozen(vg, y, tr, va), **val_finetuned(vg, va)}
    rows = []
    for name, (sc, thr) in val_scores.items():
        for v in VARIANTS:
            rows.append({"model": name, "version": v, **metrics(y[va], sc[v], thr), "seuil": thr})
    vdf = pd.DataFrame(rows)
    vdf.to_csv(OUT / "results_validation_robustesse.csv", index=False)
    val = vdf.pivot(index="model", columns="version", values="f1")[list(VARIANTS)]

    print("\n2) Classement des modèles (validation uniquement)")
    rank = pd.DataFrame({"F1 moyen val": val.mean(1).round(3), "pire F1 val": val.min(1).round(3),
                         "légèreté": {m[0]: m[2] for m in MODELS}})
    rank = rank.sort_values(["F1 moyen val", "pire F1 val", "légèreté"], ascending=[False, False, True])
    print(rank.to_string())
    chosen = rank.index[0]
    print(f"→ meilleur sur la validation : {chosen} (voir test_phrases.py avant de le déployer)")

    print("\n3) Test (rapporté après le classement, sans rien régler dessus)")
    t = pd.concat([pd.read_csv(OUT / "results_frozen.csv"),
                   pd.read_csv(OUT / "results_finetune_xlm-roberta-base.csv"),
                   pd.read_csv(OUT / "results_finetune_xlm-roberta-base_aug.csv")])
    t = t.replace({"model": {m[1]: m[0] for m in MODELS}})
    test = t[t.split == SPLIT].pivot(index="model", columns="version", values="f1")[list(VARIANTS)]
    lot = t[t.split == "split_lot"].pivot(index="model", columns="version", values="f1")[list(VARIANTS)]

    table = pd.concat({"validation": val, "test (aléatoire)": test, "test (par lot)": lot}, axis=1)
    table = table.loc[[m[0] for m in MODELS]]
    table.to_csv(OUT / "comparaison_finale.csv")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())
    figure(val, test, chosen)
    print(f"\nOK -> {OUT / 'comparaison_finale.csv'}, {FIG / 'texte_comparaison_modeles.png'}")
