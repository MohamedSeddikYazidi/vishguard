"""Deep Learning (2/2) : fine-tuning complet d'un Transformer multilingue pour la classification.

Contrairement à run_frozen.py (encodeur figé + régression logistique), ici **les poids du Transformer
sont réentraînés** sur la tâche vishing / légitime (AutoModelForSequenceClassification, tête de
classification sur le token <s>/[CLS]).

Entraînement prévu sur GPU (Kaggle) ; le script marche aussi sur CPU (lent). Choix :
- les 26 premiers mots seulement (max 96 tokens) → calcul court ;
- la grande table d'embeddings de mots (250 000 tokens × 768 ≈ 190 M paramètres) est **gelée** :
  elle contient le vocabulaire des 100 langues, inutile à modifier, et la geler divise la mémoire par 3 ;
- 3 époques, AdamW, taux d'apprentissage 2e-5 avec montée progressive (warm-up 10 %) puis décroissance ;
- on garde l'époque qui a la plus petite perte sur la validation (arrêt précoce).

Règle du jeu de test : le test n'est JAMAIS utilisé pendant l'entraînement ni pour régler quoi que ce soit.
L'époque retenue et le seuil sont choisis sur la validation ; le test n'est prédit qu'une fois, à la fin.
Les découpages sont ceux du projet (splits_texte.csv / audio_only/common.py), vérifiés au démarrage.

Option --augment : **augmentation de données** construite à partir des textes d'entraînement eux-mêmes
(aucune donnée externe). À chaque époque, chaque texte d'entraînement peut perdre sa première phrase
(30 %) et/ou recevoir des fautes de transcription simulées (30 %). Le modèle ne peut plus se reposer
sur les formules d'ouverture (« Bonjour », « Attention ! ») et devient robuste aux erreurs de transcription.

Usage :
    python run_finetune.py                              # xlm-roberta-base
    python run_finetune.py xlm-roberta-base --augment   # + augmentation de données
    python run_finetune.py intfloat/multilingual-e5-small
    python run_finetune.py ... --save                   # sauvegarde le checkpoint (découpage officiel)
Sorties : outputs/results_finetune_<modèle>[_aug].csv     résultats par découpage et version de test
          outputs/test_predictions_finetune_<modèle>[_aug].csv  score de chaque appel de test
          outputs/finetune_<modèle>[_aug].log             journal d'entraînement
          outputs/checkpoint_<modèle>[_aug]/              (avec --save) poids + tokenizer + vishguard_config.json
"""
import hashlib
import json
import math
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT, SEED, first_words, load_vishguard
from evaluate import best_threshold, metrics
from robustness import N_WORDS, VARIANTS, bruit, sans_ouverture, variant_texts

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = ARGS[0] if ARGS else "xlm-roberta-base"
AUGMENT, SAVE, QUICK = "--augment" in sys.argv, "--save" in sys.argv, "--quick" in sys.argv
TAG = MODEL.split("/")[-1] + ("_aug" if AUGMENT else "") + ("_quick" if "--quick" in sys.argv else "")
PREFIX = "query: " if "e5" in MODEL else ""
EPOCHS, BS, LR, MAX_LEN = (1, 16, 2e-5, 96) if QUICK else (3, 16, 2e-5, 96)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU sur Google Colab, sinon processeur


def fingerprint(ids) -> str:
    """Empreinte des identifiants : identique sur le PC et sur Kaggle ⇔ même découpage."""
    return hashlib.md5(",".join(sorted(ids)).encode()).hexdigest()[:12]


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def augment(text: str, rng: random.Random) -> str:
    """Version aléatoire d'un texte d'entraînement complet, puis 26 premiers mots."""
    if rng.random() < 0.3:
        text = sans_ouverture(text)
    if rng.random() < 0.3:
        text = bruit(text, rng.randrange(10**9))
    return first_words(text, N_WORDS)


@torch.inference_mode()
def predict(model, tok, texts, bs=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok([PREFIX + t for t in texts[i:i + bs]], padding=True, truncation=True,
                max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        out.append(torch.softmax(model(**b).logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def train_one(split, vg, texts, log):
    seed_all()
    y = vg.label.to_numpy()
    tr, va, te = (np.flatnonzero(vg[split].to_numpy() == s) for s in ("train", "val", "test"))
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "découpages qui se chevauchent"
    log(f"[{split}] train {len(tr)} · validation {len(va)} · test {len(te)} · "
        f"empreinte du test {fingerprint(vg.id.to_numpy()[te])}")
    if QUICK:
        tr, va, te = tr[:160], va[:64], te[:64]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEVICE)
    model.base_model.embeddings.word_embeddings.weight.requires_grad = False   # gel du vocabulaire
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    log(f"[{split}] paramètres entraînés : {n_train / 1e6:.0f} M "
        f"(sur {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M)")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BS)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(SEED)
    full = vg.text.to_numpy()
    val_texts = [texts["normal"][i] for i in va]
    best = (float("inf"), None, 0)

    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, order, tot = time.time(), rng.sample(list(tr), len(tr)), 0.0
        for k in range(0, len(order), BS):
            idx = order[k:k + BS]
            batch = [augment(full[i], rng) if AUGMENT else texts["normal"][i] for i in idx]
            b = tok([PREFIX + t for t in batch], padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            loss = cross_entropy(model(**b).logits, torch.as_tensor(y[idx], device=DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(idx)
        pv = predict(model, tok, val_texts)
        vloss = float(-np.mean(np.log(np.where(y[va] == 1, pv, 1 - pv) + 1e-9)))
        log(f"[{split}] époque {ep}/{EPOCHS} : perte train {tot / len(tr):.4f} · perte val {vloss:.4f} · "
            f"F1 val {metrics(y[va], pv)['f1']:.3f} · {time.time() - t0:.0f} s")
        if vloss < best[0]:
            best = (vloss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)

    model.load_state_dict(best[1])
    log(f"[{split}] meilleure époque (perte val la plus basse) : {best[2]}")
    thr = best_threshold(y[va], predict(model, tok, val_texts))
    # ---- à partir d'ici seulement, le test est utilisé (une seule prédiction, rien n'est réglé) ----
    rows, preds = [], pd.DataFrame({"id": vg.id.to_numpy()[te], "split": split,
                                    "language": vg.language.to_numpy()[te], "label": y[te]})
    for v in VARIANTS:
        p = predict(model, tok, [texts[v][i] for i in te])
        preds[f"score_{v}"] = p
        r = {"model": f"{MODEL.split('/')[-1]} (fine-tuné{' + augmentation' if AUGMENT else ''})",
             "type": "Transformer fine-tuné", "split": split, "version": v,
             **metrics(y[te], p, thr), "seuil": thr}
        rows.append(r)
        log(f"[{split}] test {v:22} F1={r['f1']:.3f} AUC={r['auc']:.3f}")
    preds["seuil"] = thr
    if SAVE and split == "split_random":
        d = OUT / f"checkpoint_{TAG}"
        model.save_pretrained(d); tok.save_pretrained(d)
        (d / "vishguard_config.json").write_text(json.dumps({
            "base_model": MODEL, "augmentation": AUGMENT, "split": split, "best_epoch": best[2],
            "threshold_from_validation": thr, "n_words": N_WORDS, "max_length": MAX_LEN, "prefix": PREFIX,
            "epochs": EPOCHS, "lr": LR, "batch_size": BS, "seed": SEED,
            "test_fingerprint": fingerprint(vg.id.to_numpy()[te]),
            "trained_on": f"VISHGUARD train ({len(tr)} appels), époque choisie sur validation ({len(va)})",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"checkpoint sauvegardé -> {d}")
    return rows, preds


if __name__ == "__main__":
    torch.set_num_threads(8)
    vg = load_vishguard()
    texts = {v: variant_texts(vg, v) for v in VARIANTS}
    logf = open(OUT / f"finetune_{TAG}.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    log(f"=== {MODEL} · augmentation={AUGMENT} · {EPOCHS} époques · lr={LR} · lot={BS} · {DEVICE} ===")
    rows, preds = [], []
    for split in ["split_random", "split_lot"]:
        r, p = train_one(split, vg, texts, log)
        rows += r; preds.append(p)
    if True:  # en mode --quick, les fichiers portent le suffixe _quick (simple test du script)
        pd.DataFrame(rows).to_csv(OUT / f"results_finetune_{TAG}.csv", index=False)
        pd.concat(preds).to_csv(OUT / f"test_predictions_finetune_{TAG}.csv", index=False)
        log(f"OK -> {OUT / f'results_finetune_{TAG}.csv'}")
