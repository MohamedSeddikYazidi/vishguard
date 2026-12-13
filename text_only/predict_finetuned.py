"""Utiliser sur le PC un modèle fine-tuné sur Kaggle (checkpoint récupéré dans outputs/).

Usage :
    python predict_finetuned.py --verifier                       # recalcule le test sur le PC et compare à Kaggle
    python predict_finetuned.py "Bonjour, je suis l'agent de votre banque…"
    python predict_finetuned.py appel.txt [dossier/ ...]
    python predict_finetuned.py --checkpoint outputs/checkpoint_xlm-roberta-base_aug "phrase"

Par défaut : le checkpoint le plus récent dans outputs/checkpoint_*.
Le seuil utilisé est celui choisi sur la VALIDATION pendant l'entraînement (vishguard_config.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import OUT, clean, first_words, load_vishguard
from evaluate import metrics
from robustness import VARIANTS, variant_texts

sys.stdout.reconfigure(encoding="utf-8")


def load(ckpt: Path):
    cfg = json.loads((ckpt / "vishguard_config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
    return cfg, tok, model


@torch.inference_mode()
def scores(texts, cfg, tok, model, bs=32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        b = tok([cfg["prefix"] + t for t in texts[i:i + bs]], padding=True, truncation=True,
                max_length=cfg["max_length"], return_tensors="pt")
        out.append(torch.softmax(model(**b).logits, -1)[:, 1].numpy())
    return np.concatenate(out)


def verifier(ckpt, cfg, tok, model):
    """Recalcule les scores du test officiel sur le PC et les compare à ceux calculés sur Kaggle."""
    vg = load_vishguard()
    te = np.flatnonzero(vg.split_random.to_numpy() == "test")
    tag = ckpt.name.removeprefix("checkpoint_")
    kag = pd.read_csv(OUT / f"test_predictions_finetune_{tag}.csv").query("split == 'split_random'").set_index("id")
    te = te[np.isin(vg.id.to_numpy()[te], kag.index)]   # appels présents dans le fichier de Kaggle
    y, thr = vg.label.to_numpy()[te], cfg["threshold_from_validation"]
    print(f"Seuil (choisi sur la validation à Kaggle) : {thr:.2f}\n")
    for v in VARIANTS:
        p = scores([variant_texts(vg, v)[i] for i in te], cfg, tok, model)
        diff = np.abs(p - kag.loc[vg.id.to_numpy()[te], f"score_{v}"].to_numpy()).max()
        m = metrics(y, p, thr)
        print(f"{v:22} PC : F1={m['f1']:.3f} AUC={m['auc']:.3f}   écart max avec Kaggle = {diff:.4f}")
    print("\n→ écarts ≈ 0 : le checkpoint récupéré donne les mêmes résultats sur le PC.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--checkpoint" in args:
        k = args.index("--checkpoint"); ckpt = Path(args[k + 1]); del args[k:k + 2]
    else:
        found = sorted(OUT.glob("checkpoint_*"), key=lambda p: p.stat().st_mtime)
        if not found:
            sys.exit("Aucun checkpoint dans outputs/ : décompressez checkpoint_<modèle>.zip de Kaggle dans text_only/outputs/")
        ckpt = found[-1]
    cfg, tok, model = load(ckpt)
    print(f"Modèle : {ckpt.name} ({cfg['base_model']}, fine-tuné sur Kaggle, {cfg['trained_on']})\n")
    if "--verifier" in args:
        verifier(ckpt, cfg, tok, model)
        sys.exit()
    items = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            items += [(f.name, f.read_text(encoding="utf-8")) for f in sorted(p.glob("*.txt"))]
        elif p.suffix == ".txt" and p.exists():
            items.append((p.name, p.read_text(encoding="utf-8")))
        else:
            items.append((a[:45] + ("…" if len(a) > 45 else ""), a))
    if not items:
        sys.exit(__doc__)
    texts = [first_words(clean(t), cfg["n_words"]) for _, t in items]
    for (name, _), s in zip(items, scores(texts, cfg, tok, model)):
        print(f"{name:48} score={s:.3f}  ->  {'VISHING' if s >= cfg['threshold_from_validation'] else 'légitime'}")
