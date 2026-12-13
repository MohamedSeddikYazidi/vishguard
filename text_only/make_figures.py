"""Figures de synthèse de la branche texte (et comparaison avec l'audio).

1. outputs/figures/texte_vs_audio.png : F1 macro texte et audio sur le test VISHGUARD (aléatoire et par lot)
2. outputs/figures/texte_cross_lingual.png : entraîné sur 2 langues, testé sur la 3ᵉ
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, ROOT

FIG = OUT / "figures"
AUD = ROOT / "audio_only" / "outputs"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def hbars(ax, labels, series, colors, names, ref=0.5, ref_label="hasard"):
    n, h = len(series), 0.8 / len(series)
    y = np.arange(len(labels))[::-1]
    for k, (vals, c, name) in enumerate(zip(series, colors, names)):
        pos = y + (n - 1) / 2 * h - k * h
        ax.barh(pos, vals, height=h * 0.9, color=c, label=name, zorder=2)
        for p, v in zip(pos, vals):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=10, color=TXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.09)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.tick_params(length=0)
    ax.axvline(ref, color=TXT2, ls="--", lw=1, zorder=3)
    ax.text(ref, len(labels) - 0.45, ref_label, color=TXT2, fontsize=9, ha="center")
    ax.set_xlabel("AUC")


def fig_texte_vs_audio():
    tf = pd.read_csv(OUT / "results_tfidf.csv")
    em = pd.read_csv(OUT / "results_emb_multilingual-e5-small.csv")
    win = [w for w in tf.window.unique() if "premiers" in w][0]

    # VISHGUARD uniquement : F1 macro sur le test, découpage aléatoire et découpage par lot.
    def txt(df, model_prefix):
        d = df[(df.window == win) & df.model.str.startswith(model_prefix)]
        return tuple(d[d["eval"] == f"VISHGUARD {s}"].f1.iloc[0] for s in ("split_random", "split_lot"))

    ai = pd.concat([pd.read_csv(AUD / "results_handcrafted_crop10.csv"), pd.read_csv(AUD / "results_wav2vec_crop10.csv")])

    def aud(fs, clf):
        d = ai[(ai.features == fs) & (ai.classifier == clf)]
        return tuple(d[d.split == s].test_f1_macro.iloc[0] for s in ("split_random", "split_lot"))

    items = [("Audio · prosodie seule", aud("prosodie seule", "xgboost")),
             ("Audio · MFCC + prosodie", aud("propre (sans artefacts)", "xgboost")),
             ("Audio · XLS-R 300m", aud("wav2vec2", "logreg")),
             ("Texte · longueur seule", txt(tf, "longueur seule")),
             ("Texte · TF-IDF caractères", txt(tf, "TF-IDF caractères")),
             ("Texte · multilingual-e5", txt(em, "multilingual-e5-small"))]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    hbars(ax, [i[0] for i in items], [[i[1][0] for i in items], [i[1][1] for i in items]], [BLUE, ORANGE],
          ["test – découpage aléatoire", "test – lots jamais vus"])
    ax.set_xlabel("F1 macro")
    ax.set_title("VISHGUARD : texte et audio sur les 10 premières secondes (F1 macro, test)",
                 loc="left", color=TXT, fontsize=13, pad=14)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "texte_vs_audio.png", dpi=160)
    plt.close(fig)


def fig_cross_lingual():
    r = pd.read_csv(OUT / "results_cross_lingual.csv")
    r = r[r.window.str.contains("premiers")]
    langs = [("en", "Anglais\n(train fr + ar)"), ("fr", "Français\n(train en + ar)"), ("ar", "Arabe\n(train en + fr)")]
    models = [("TF-IDF caractères", ORANGE), ("TF-IDF mots", BLUE), ("multilingual-e5-small", AQUA)]
    series = [[r[(r.model == m) & (r.langue_test == l)].auc.iloc[0] for l, _ in langs] for m, _ in models]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    hbars(ax, [l[1] for l in langs], series, [c for _, c in models], [m for m, _ in models])
    ax.set_title("Langue jamais vue : vers l'arabe (autre alphabet), seul l'encodeur multilingue transfère",
                 loc="left", color=TXT, fontsize=12.5, pad=14)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "texte_cross_lingual.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_texte_vs_audio()
    fig_cross_lingual()
    print("OK ->", FIG)
