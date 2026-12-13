"""Deep Learning avancé (1/2) : encodeurs audio pré-entraînés plus grands, gelés + régression logistique.

Compare, sur VISHGUARD uniquement et sur les 5 versions de robustness_audio.py :
- XLS-R 300m (modèle actuel : couche 12) ;
- XLS-R 1B (version plus grande, 128 langues) ;
- WavLM-large (très bon sur la voix et l'émotion, pré-entraîné surtout en anglais).

Protocole (identique au reste du projet) :
- représentation d'un appel = moyenne + écart-type temporels d'une couche ;
- régression logistique (StandardScaler, C = 0,01) entraînée sur train, version normale ;
- seuil choisi sur la validation, version normale ;
- la COUCHE est choisie sur la validation : F1 moyen sur les 5 versions de validation (puis AUC moyenne) ;
- le test est mesuré une seule fois, avec la couche et le seuil choisis sur la validation.

À lancer sur GPU (Kaggle). Usage : python run_frozen_audio.py [modèle ...] [--quick]
Sorties : outputs/results_frozen_audio.csv, outputs/layers_frozen_audio.csv,
          outputs/test_predictions_frozen_audio.csv, outputs/feats_<modèle>_L<couche>.npz, outputs/frozen_audio.log
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, AutoModel

from common import OUT, fingerprint, load_clip, load_vishguard_audio
from robustness_audio import VARIANTS, variant

DEFAULT = ["facebook/wav2vec2-xls-r-300m", "facebook/wav2vec2-xls-r-1b", "microsoft/wavlm-large"]
SPLITS = ["split_random", "split_lot"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUICK = "--quick" in sys.argv
TAG_SUFFIX = "_quick" if QUICK else ""
LOG = open(OUT / f"frozen_audio{TAG_SUFFIX}.log", "a", encoding="utf-8")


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
            "auc": roc_auc_score(y, p)}


@torch.inference_mode()
def all_layers(waves, fe, model, bs=8) -> np.ndarray:
    """(N, couches, 2·D) : moyenne + écart-type de chaque couche. Les appels de même longueur
    sont traités ensemble (pas de remplissage, donc résultat identique au traitement un par un)."""
    out = [None] * len(waves)
    by_len = {}
    for k, w in enumerate(waves):
        by_len.setdefault(len(w), []).append(k)
    for idx in by_len.values():
        for a in range(0, len(idx), bs):
            b = idx[a:a + bs]
            x = fe([waves[k] for k in b], sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                hs = model(x, output_hidden_states=True).hidden_states
            v = torch.stack([torch.cat([h.float().mean(1), h.float().std(1)], -1) for h in hs], 1)
            v = v.cpu().numpy().astype(np.float16)                          # (B, couches, 2·D)
            for j, k in enumerate(b):
                out[k] = v[j]
    return np.stack(out)


def fit_eval(X, y, tr, va):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    m.fit(X["normal"][tr].astype(np.float32), y[tr])
    thr = best_threshold(y[va], m.predict_proba(X["normal"][va].astype(np.float32))[:, 1])
    return m, thr


def layer_score(F, layer, y, tr, va):
    X = {v: F[v][:, layer] for v in F}
    m, thr = fit_eval(X, y, tr, va)
    r = [metrics(y[va], m.predict_proba(X[v][va].astype(np.float32))[:, 1], thr) for v in X]
    return layer, np.mean([x["f1"] for x in r]), np.mean([x["auc"] for x in r]), r[0]["f1"]


if __name__ == "__main__":
    models = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT
    vg = load_vishguard_audio()
    if QUICK:   # petit échantillon équilibré, pour vérifier que tout s'exécute (scores sans valeur)
        vg = vg.groupby(["split_random", "label"]).head(4).reset_index(drop=True)
    y = vg.label.to_numpy()
    splits = ["split_random"] if QUICK else SPLITS
    for s in splits:
        tr, va, te = (vg[s].to_numpy() == p for p in ("train", "val", "test"))
        assert not (tr & te).any() and not (va & te).any()
        log(f"[{s}] train {tr.sum()} · validation {va.sum()} · test {te.sum()} · empreinte du test {fingerprint(vg.id[te])}")

    t0 = time.time()
    clips = [load_clip(p) for p in vg.clip_path]
    log(f"{len(clips)} extraits chargés en {time.time() - t0:.0f} s · {DEVICE}")

    rows, layer_rows, preds = [], [], []
    for name in models:
        tag = name.split("/")[-1]
        fe = AutoFeatureExtractor.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(DEVICE).eval()
        F = {}
        for v in VARIANTS:
            t0 = time.time()
            F[v] = all_layers([variant(c, v, i) for c, i in zip(clips, vg.id)], fe, model)
            log(f"{tag} {v} : {F[v].shape[1]} couches encodées en {time.time() - t0:.0f} s")
        del model
        torch.cuda.empty_cache()
        n_layers = F["normal"].shape[1]
        step = 2 if n_layers > 30 else 1
        candidates = sorted(set(range(1, n_layers, step)) | ({12} if "300m" in tag else set()))
        for s in splits:
            tr, va, te = (vg[s].to_numpy() == p for p in ("train", "val", "test"))
            scores = Parallel(n_jobs=4, prefer="threads")(delayed(layer_score)(F, L, y, tr, va) for L in candidates)
            for L, f1m, aucm, f1n in scores:
                layer_rows.append({"model": tag, "split": s, "layer": L, "val_f1_moyen": f1m,
                                   "val_auc_moyenne": aucm, "val_f1_normal": f1n})
            best = max(scores, key=lambda r: (round(r[1], 3), round(r[2], 4)))[0]
            roles = {best: "couche choisie sur la validation"}
            if "300m" in tag and best != 12:
                roles[12] = "couche 12 (modèle actuel)"
            for L, role in roles.items():
                X = {v: F[v][:, L] for v in F}
                m, thr = fit_eval(X, y, tr, va)
                for v in VARIANTS:
                    for part, mask in [("validation", va), ("test", te)]:
                        p = m.predict_proba(X[v][mask].astype(np.float32))[:, 1]
                        rows.append({"model": tag, "role": role, "layer": L, "split": s, "version": v,
                                     "ensemble": part, **metrics(y[mask], p, thr), "seuil": thr})
                        if part == "test":
                            preds += [{"model": tag, "layer": L, "split": s, "version": v, "id": i,
                                       "label": yy, "score": float(pp), "seuil": thr}
                                      for i, yy, pp in zip(vg.id[mask], y[mask], p)]
                r = {v: [x for x in rows if x["model"] == tag and x["layer"] == L and x["split"] == s
                         and x["version"] == v and x["ensemble"] == "test"][0]["f1"] for v in VARIANTS}
                log(f"[{s}] {tag} couche {L:2d} ({role}) · test F1 " + " · ".join(f"{v} {f:.3f}" for v, f in r.items()))
            if s == "split_random":
                np.savez_compressed(OUT / f"feats_{tag}_L{best}{TAG_SUFFIX}.npz", ids=vg.id.to_numpy(),
                                    **{v: F[v][:, best] for v in VARIANTS})
        del F
        pd.DataFrame(rows).to_csv(OUT / f"results_frozen_audio{TAG_SUFFIX}.csv", index=False)
        pd.DataFrame(layer_rows).to_csv(OUT / f"layers_frozen_audio{TAG_SUFFIX}.csv", index=False)
        pd.DataFrame(preds).to_csv(OUT / f"test_predictions_frozen_audio{TAG_SUFFIX}.csv", index=False)
    log(f"OK -> {OUT / f'results_frozen_audio{TAG_SUFFIX}.csv'}")
