"""Persist verified per-call validation results outside aggregate reports."""

import re

import numpy as np
from scipy.special import expit

from src.data.multimodal import frozen_samples
from src.training.checkpoint import write_json
from src.training.metrics import LANGUAGES
from src.training.similarity import GROUP_PROTOCOL, prediction_groups


def prediction_payload(results, samples, groups):
    expected = [(row["id"], row["label"], row["language"]) for row in samples]
    if (
        not expected
        or len({row[0] for row in expected}) != len(expected)
        or any(row.get("partition") != "val" for row in samples)
        or tuple(results["examples"]) != tuple(expected)
    ):
        raise ValueError("prediction metadata differs from frozen validation manifest")
    labels, logits, probabilities, predicted = (
        np.asarray(results[key])
        for key in ("labels", "logits", "probabilities", "predictions")
    )
    if any(
        array.shape != (len(expected),)
        for array in (labels, logits, probabilities, predicted)
    ):
        raise ValueError("prediction fields must match frozen validation size")
    if (
        not np.isin(labels, [0, 1]).all()
        or not np.isin(predicted, [0, 1]).all()
        or not np.array_equal(labels, [row[1] for row in expected])
        or any(row[2] not in LANGUAGES or not groups.get(row[0]) for row in expected)
        or not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
        or not np.allclose(probabilities, expit(logits), rtol=1e-6, atol=1e-7)
        or not np.array_equal(predicted, probabilities >= 0.5)
    ):
        raise ValueError("invalid binary validation prediction")
    return {
        "partition": "val",
        "threshold": 0.5,
        "class_mapping": {"legitimate": 0, "fraudulent": 1},
        "group_protocol": GROUP_PROTOCOL,
        "predictions": [
            {
                "call_id": identifier,
                "frozen_transcript_group_id": groups[identifier],
                "language": language,
                "true_label": int(label),
                "raw_logit": float(logit),
                "fraud_probability": float(probability),
                "predicted_label": int(prediction),
            }
            for (identifier, label, language), logit, probability, prediction in zip(
                expected, logits, probabilities, predicted, strict=True
            )
        ],
    }


def save_predictions(root, run_id, results, split, *, samples=None):
    if samples is None:
        samples = frozen_samples(root, split, partitions=("train", "val"))
    payload = prediction_payload(results, samples["val"], prediction_groups(samples))
    return write_private(root, run_id, payload)


def write_private(root, run_id, payload):
    if re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is None:
        raise ValueError("invalid private artifact name")
    directory = root / "artifacts/training/private"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("private artifact directory escapes the workspace")
    path = directory / f"{run_id}.json"
    write_json(path, payload)
    return path.relative_to(root).as_posix()
