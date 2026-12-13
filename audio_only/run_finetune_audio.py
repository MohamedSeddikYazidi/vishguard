"""Deep Learning avancé (2/2) : fine-tuning complet de XLS-R 300m pour classer vishing / légitime.

Au lieu de garder l'encodeur gelé, on réentraîne tout le réseau (sauf le premier bloc convolutif,
qui transforme le son brut et reste figé) avec une petite tête de classification
(moyenne pondérée des couches → moyenne dans le temps → couche linéaire).

Protocole (identique au reste du projet) :
- entraînement sur train (10 s par appel) ; option --augment : versions aléatoires des appels de train
  (fenêtre décalée de 0 à 5 s, ligne téléphonique, bruit, et pauses retirées OU insérées dans les appels
  des deux classes, pour que la structure des pauses ne renseigne plus sur la classe) ;
- époque retenue : perte la plus basse sur la validation (version normale) ;
- seuil : choisi sur la validation (version normale) ;
- mesures sur les 5 versions de la validation (pour classer les modèles) et du test (pour annoncer).
Le test n'est utilisé qu'à la toute fin, une fois l'entraînement terminé.

À lancer sur GPU (Kaggle).
Usage : python run_finetune_audio.py [modèle] [--augment] [--save] [--quick]
Sorties : outputs/results_finetune_audio_<tag>.csv, outputs/test_predictions_finetune_audio_<tag>.csv,
          outputs/finetune_audio_<tag>.log, outputs/checkpoint_audio_<tag>/ (avec --save, découpage aléatoire)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, get_linear_schedule_with_warmup

from common import OUT, fingerprint, load_clip, load_vishguard_audio
from robustness_audio import VARIANTS, augment, variant

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = ARGS[0] if ARGS else "facebook/wav2vec2-xls-r-300m"
AUG, SAVE, QUICK = "--augment" in sys.argv, "--save" in sys.argv, "--quick" in sys.argv
EPOCHS = 1 if QUICK else 4
LR, HEAD_LR, BS, ACC, SEED = 3e-5, 1e-3, 8, 2, 42      # lot effectif = 8 × 2 = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TAG = MODEL.split("/")[-1] + ("_aug" if AUG else "") + ("_quick" if QUICK else "")
LOG = open(OUT / f"finetune_audio_{TAG}.log", "a", encoding="utf-8")


def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def best_threshold(y, p) -> float:
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[np.argmax([f1_score(y, p >= t, average="macro") for t in grid])])


def metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


@torch.inference_mode()
def predict(model, fe, waves, labels=None, bs=16):
    """Score de vishing de chaque appel (+ perte moyenne si labels). Appels groupés par longueur."""
    model.eval()
    out, loss, by_len = np.zeros(len(waves)), 0.0, {}
    for k, w in enumerate(waves):
        by_len.setdefault(len(w), []).append(k)
    for idx in by_len.values():
        for a in range(0, len(idx), bs):
            b = idx[a:a + bs]
            x = fe([waves[k] for k in b], sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                logits = model(x).logits.float()
            out[b] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
            if labels is not None:
                loss += torch.nn.functional.cross_entropy(
                    logits, torch.tensor(labels[b], device=DEVICE), reduction="sum").item()
    return out, loss / len(waves)


def run(split, vg, clips, y, fe):
    ids = vg.id.to_numpy()
    tr, va, te = (vg[split].to_numpy() == p for p in ("train", "val", "test"))
    assert not (tr & te).any() and not (va & te).any()
    log(f"[{split}] train {tr.sum()} · validation {va.sum()} · test {te.sum()} · empreinte du test {fingerprint(ids[te])}")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AutoModelForAudioClassification.from_pretrained(MODEL, num_labels=2, use_weighted_layer_sum=True).to(DEVICE)
    model.freeze_feature_encoder()
    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("wav2vec2.", "wavlm."))]
    body = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("wav2vec2.", "wavlm."))]
    opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
    tr_idx, va_idx, te_idx = np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(te)
    n_steps = EPOCHS * int(np.ceil(len(tr_idx) / BS / ACC))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * n_steps), n_steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    log(f"[{split}] paramètres entraînés : {sum(p.numel() for p in body + head) / 1e6:.0f} M "
        f"(sur {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M)")

    val_normal = [variant(clips[k], "normal", ids[k]) for k in va_idx]
    best = (np.inf, None, 0)
    for ep in range(1, EPOCHS + 1):
        t0, model.train(), opt.zero_grad()
        perm, total = rng.permutation(tr_idx), 0.0
        for step, a in enumerate(range(0, len(perm), BS), 1):
            b = perm[a:a + BS]
            waves = [augment(clips[k], y[k], rng) if AUG else variant(clips[k], "normal", ids[k]) for k in b]
            x = fe(waves, sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = model(x, labels=torch.tensor(y[b], device=DEVICE)).loss
            scaler.scale(loss / ACC).backward()
            total += loss.item() * len(b)
            if step % ACC == 0 or a + BS >= len(perm):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
        p_va, l_va = predict(model, fe, val_normal, y[va_idx])
        f1v = metrics(y[va_idx], p_va, best_threshold(y[va_idx], p_va))["f1"]
        log(f"[{split}] époque {ep}/{EPOCHS} : perte train {total / len(perm):.4f} · perte val {l_va:.4f} · "
            f"F1 val {f1v:.3f} · {time.time() - t0:.0f} s")
        if l_va < best[0]:
            best = (l_va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    log(f"[{split}] meilleure époque (perte val la plus basse) : {best[2]}")

    p_va, _ = predict(model, fe, val_normal)
    thr = best_threshold(y[va_idx], p_va)
    rows, pred = [], pd.DataFrame({"id": ids[te_idx], "split": split, "label": y[te_idx]})
    for v in VARIANTS:                                         # test : seulement maintenant, une seule fois
        for part, idx in [("validation", va_idx), ("test", te_idx)]:
            p, _ = predict(model, fe, [variant(clips[k], v, ids[k]) for k in idx])
            rows.append({"model": TAG, "split": split, "version": v, "ensemble": part,
                         **metrics(y[idx], p, thr), "seuil": thr})
            if part == "test":
                pred[f"score_{v}"] = p
        r = rows[-1]
        log(f"[{split}] test {v:14} F1={r['f1']:.3f} AUC={r['auc']:.3f}   (validation F1={rows[-2]['f1']:.3f})")
    pred["seuil"] = thr

    if SAVE and split == "split_random":
        d = OUT / f"checkpoint_audio_{TAG}"
        model.half().save_pretrained(d)
        fe.save_pretrained(d)
        (d / "vishguard_config.json").write_text(json.dumps({
            "base_model": MODEL, "augmentation": AUG, "split": split, "best_epoch": best[2],
            "threshold_from_validation": thr, "window_s": 10, "epochs": EPOCHS, "lr": LR, "batch_size": BS * ACC,
            "seed": SEED, "test_fingerprint": fingerprint(ids[te]),
            "trained_on": f"VISHGUARD train ({tr.sum()} appels), époque choisie sur validation ({va.sum()})"},
            indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"checkpoint sauvegardé -> {d}")
    del model
    torch.cuda.empty_cache()
    return rows, pred


if __name__ == "__main__":
    log(f"=== {MODEL} · augmentation={AUG} · {EPOCHS} époques · lr={LR} · lot={BS * ACC} · {DEVICE} ===")
    vg = load_vishguard_audio()
    if QUICK:   # petit échantillon équilibré, pour vérifier que tout s'exécute (scores sans valeur)
        vg = vg.groupby(["split_random", "label"]).head(4).reset_index(drop=True)
    t0 = time.time()
    clips, y = [load_clip(p) for p in vg.clip_path], vg.label.to_numpy()
    log(f"{len(clips)} extraits chargés en {time.time() - t0:.0f} s")
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    rows, preds = [], []
    for split in (["split_random"] if QUICK else ["split_random", "split_lot"]):
        r, p = run(split, vg, clips, y, fe)
        rows += r
        preds.append(p)
        pd.DataFrame(rows).to_csv(OUT / f"results_finetune_audio_{TAG}.csv", index=False)
        pd.concat(preds).to_csv(OUT / f"test_predictions_finetune_audio_{TAG}.csv", index=False)
    log(f"OK -> {OUT / f'results_finetune_audio_{TAG}.csv'}")
