"""Fine-tune a multilingual Transformer (default xlm-roberta-base) on the shared split. Run on GPU (Kaggle).

    python -m src.models.text_finetune                          # xlm-roberta-base
    python -m src.models.text_finetune xlm-roberta-base --augment --save
    python -m src.models.text_finetune ... --quick              # tiny run, only to check the code

- input: first 26 words, max 96 tokens; the word-embedding table (250k tokens x 768) is frozen;
- 3 epochs, AdamW lr 2e-5, batch 16, 10 % warm-up, gradient clipping 1.0, seed 42 (fixed in advance);
- kept epoch = lowest val loss (normal variant); threshold = best val macro-F1 (normal variant);
- --augment (train only): drop the first sentence (30 %) and/or simulated ASR noise (30 %);
- the 4 variants are scored on val (ranking) and on test, which is used once, after training.

Outputs: artifacts/results/text_finetune_<tag>.csv (+ team-format json for the normal variant)
         artifacts/fusion/text_scores_<tag>.csv, artifacts/logs/text_finetune_<tag>.log
         artifacts/checkpoints/text_<tag>/ with --save (weights + tokenizer + vishguard_config.json)
"""
from __future__ import annotations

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

from src.data.text_pipeline import VARIANTS, augment, variant_texts
from src.data.vishguard_meta import ARTIFACTS, best_threshold, fingerprint, load_meta, split_masks
from src.evaluation.metrics import evaluate, save_results

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = ARGS[0] if ARGS else "xlm-roberta-base"
AUGMENT, SAVE, QUICK = "--augment" in sys.argv, "--save" in sys.argv, "--quick" in sys.argv
TAG = MODEL.split("/")[-1] + ("_aug" if AUGMENT else "") + ("_quick" if QUICK else "")
PREFIX = "query: " if "e5" in MODEL else ""
EPOCHS, BS, LR, MAX_LEN, SEED = (1 if QUICK else 3), 16, 2e-5, 96, 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
(ARTIFACTS / "logs").mkdir(parents=True, exist_ok=True)
LOG = open(ARTIFACTS / "logs" / f"text_finetune_{TAG}.log", "a", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


@torch.inference_mode()
def predict(model, tok, texts, bs=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok([PREFIX + t for t in texts[i:i + bs]], padding=True, truncation=True,
                max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        out.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    df = load_meta()
    trm, vam, tem = split_masks(df)
    y, lang, ids = df.y.to_numpy(), df.language.to_numpy(), df.id.to_numpy()
    tr, va, te = np.flatnonzero(trm), np.flatnonzero(vam), np.flatnonzero(tem)
    log(f"=== {MODEL} · augment={AUGMENT} · {EPOCHS} epochs · lr={LR} · batch={BS} · {DEVICE} ===")
    log(f"train {len(tr)} · val {len(va)} · test {len(te)} · test fingerprint {fingerprint(ids[te])}")
    if QUICK:
        tr, va, te = tr[:160], va[:64], te[:64]
    texts = {v: variant_texts(df.script, v) for v in VARIANTS}

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEVICE)
    model.base_model.embeddings.word_embeddings.weight.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"trained parameters: {sum(p.numel() for p in params) / 1e6:.0f} M "
        f"(of {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M)")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BS)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(SEED)
    val_texts = [texts["normal"][i] for i in va]
    best = (float("inf"), None, 0)
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, order, tot = time.time(), rng.sample(list(tr), len(tr)), 0.0
        for k in range(0, len(order), BS):
            idx = order[k:k + BS]
            batch = [augment(df.script[i], rng) if AUGMENT else texts["normal"][i] for i in idx]
            b = tok([PREFIX + t for t in batch], padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            loss = cross_entropy(model(**b).logits, torch.as_tensor(y[idx], device=DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            tot += loss.item() * len(idx)
        pv = predict(model, tok, val_texts)
        vloss = float(-np.mean(np.log(np.where(y[va] == 1, pv, 1 - pv) + 1e-9)))
        log(f"epoch {ep}/{EPOCHS}: train loss {tot / len(tr):.4f} · val loss {vloss:.4f} · "
            f"val F1@0.5 {evaluate(y[va], pv)['macro_f1']:.3f} · {time.time() - t0:.0f} s")
        if vloss < best[0]:
            best = (vloss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    thr = best_threshold(y[va], predict(model, tok, val_texts))
    log(f"kept epoch (lowest val loss): {best[2]} · threshold from val: {thr:.2f}")

    # ---- test used only from here, once, nothing is tuned on it ----
    rows, fusion = [], {}
    for v in VARIANTS:
        for part, idx in (("val", va), ("test", te)):
            p = predict(model, tok, [texts[v][i] for i in idx])
            r = evaluate(y[idx], p, lang[idx], threshold=thr)
            rows.append({"model": TAG, "variant": v, "split": part, **r, "threshold": thr})
            if v == "normal":
                save_results(f"text_finetune_{TAG}", part, r, {"base_model": MODEL, "augment": AUGMENT,
                                                               "best_epoch": best[2], "threshold_from_val": thr})
                fusion[part] = pd.DataFrame({"id": ids[idx], "split": part, "y": y[idx], "score": p, "threshold": thr})
        log(f"{v:22} val F1 {rows[-2]['macro_f1']:.3f} · test F1 {rows[-1]['macro_f1']:.3f} AUC {rows[-1]['auc']:.3f}")
    (ARTIFACTS / "results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ARTIFACTS / "results" / f"text_finetune_{TAG}.csv", index=False)
    (ARTIFACTS / "fusion").mkdir(parents=True, exist_ok=True)
    pd.concat(fusion.values()).to_csv(ARTIFACTS / "fusion" / f"text_scores_finetune_{TAG}.csv", index=False)
    if SAVE:
        d = ARTIFACTS / "checkpoints" / f"text_{TAG}"
        model.half().save_pretrained(d), tok.save_pretrained(d)   # fp16: ~0.55 GB instead of 1.1 GB
        (d / "vishguard_config.json").write_text(json.dumps({
            "base_model": MODEL, "augmentation": AUGMENT, "split": "src/data/splits.json", "best_epoch": best[2],
            "threshold_from_validation": thr, "n_words": 26, "max_length": MAX_LEN, "prefix": PREFIX,
            "epochs": EPOCHS, "lr": LR, "batch_size": BS, "seed": SEED, "test_fingerprint": fingerprint(ids[te]),
        }, indent=2), encoding="utf-8")
        log(f"checkpoint -> {d}")
    log("OK")


if __name__ == "__main__":
    main()
