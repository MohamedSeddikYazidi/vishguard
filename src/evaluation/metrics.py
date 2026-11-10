"""Shared evaluation contract: every model reports the same metrics.

Overall: accuracy, macro-F1, AUC-ROC, EER. Per language: F1_en, F1_fr, F1_ar.
Results are written to artifacts/results/<run>__<split>.json and, if mlflow is
installed, logged to the `vishguard-detection` experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def eer(y_true, score) -> float:
    """Equal error rate: operating point where false-accept rate == false-reject rate."""
    fpr, tpr, _ = roc_curve(y_true, score)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def evaluate(y_true, y_score, languages=None, threshold: float = 0.5) -> dict:
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    m = {
        "n": int(len(y_true)),
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "auc": roc_auc_score(y_true, y_score),
        "eer": eer(y_true, y_score),
    }
    if languages is not None:
        languages = np.asarray(languages)
        for lang in sorted(set(languages)):
            k = languages == lang
            m[f"F1_{lang}"] = f1_score(y_true[k], y_pred[k], average="macro")
    return {k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in m.items()}


def save_results(run_name: str, split: str, metrics: dict, params: dict | None = None,
                 out_dir: str | Path = "artifacts/results") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"run": run_name, "split": split, "params": params or {}, "metrics": metrics}
    (out / f"{run_name}__{split}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    try:  # optional: only if mlflow is installed
        import mlflow

        mlflow.set_experiment("vishguard-detection")
        with mlflow.start_run(run_name=f"{run_name}:{split}"):
            mlflow.log_params(params or {})
            mlflow.log_metrics({f"{split}_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    except ImportError:
        pass