"""Partition-level binary metrics with explicit undefined values."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

LANGUAGES = {"ar": "Arabic", "en": "English", "fr": "French"}


def binary_metrics(labels, probabilities, losses, threshold, *, hard_predictions=None):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid labels")
    scored = hard_predictions is None
    if scored:
        probabilities, losses = map(np.asarray, (probabilities, losses))
        if labels.shape != probabilities.shape or labels.shape != losses.shape:
            raise ValueError("metrics require matching one-dimensional arrays")
        if not (
            np.isfinite(probabilities).all()
            and np.isfinite(losses).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
        ):
            raise ValueError("invalid probabilities or losses")
        predicted = probabilities >= threshold
    else:
        predicted = np.asarray(hard_predictions)
        if (
            probabilities is not None
            or losses is not None
            or predicted.shape != labels.shape
            or not np.isin(predicted, [0, 1]).all()
        ):
            raise ValueError("invalid hard predictions")
    tn, fp, fn, tp = (
        map(int, confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
        if len(labels)
        else (0, 0, 0, 0)
    )
    positive, negative, count = tp + fn, tn + fp, len(labels)
    values = {}
    unavailable = {}

    def set_metric(key, value, reason):
        values[key] = float(value) if value is not None else None
        if value is None:
            unavailable[key] = reason

    def ratio(key, numerator, denominator, reason):
        set_metric(key, numerator / denominator if denominator else None, reason)

    ratio("accuracy", tp + tn, count, "empty partition")
    ratio("fraud_precision", tp, tp + fp, "no predicted fraud calls")
    ratio("fraud_recall", tp, positive, "no fraud calls")
    ratio("specificity", tn, negative, "no legitimate calls")
    ratio("false_positive_rate", fp, negative, "no legitimate calls")
    ratio("fraud_f1", 2 * tp, 2 * tp + fp + fn, "no actual or predicted fraud calls")
    negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    positive_f1 = values["fraud_f1"] or 0.0
    ratio(
        "weighted_f1",
        negative * negative_f1 + positive * positive_f1,
        count,
        "empty partition",
    )
    both = bool(positive and negative)
    set_metric(
        "balanced_accuracy",
        (tp / positive + tn / negative) / 2 if both else None,
        "requires both classes",
    )
    set_metric(
        "macro_f1",
        (positive_f1 + negative_f1) / 2 if both else None,
        "requires both classes",
    )
    set_metric(
        "roc_auc",
        roc_auc_score(labels, probabilities) if scored and both else None,
        "requires both classes" if scored else "classifier provides hard labels only",
    )
    set_metric(
        "average_precision",
        average_precision_score(labels, probabilities) if scored and both else None,
        "requires both classes" if scored else "classifier provides hard labels only",
    )
    set_metric(
        "loss",
        losses.mean() if scored and count else None,
        "empty partition" if scored else "classifier provides hard labels only",
    )
    set_metric(
        "brier_score",
        np.mean((probabilities - labels) ** 2) if scored and count else None,
        "empty partition" if scored else "classifier provides hard labels only",
    )
    return {
        "metrics": values,
        "unavailable": unavailable,
        "samples": count,
        "support": {"legitimate": negative, "fraudulent": positive},
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def by_language(
    labels, probabilities, losses, languages, threshold, *, hard_predictions=None
):
    languages = np.asarray(languages)
    if len(languages) != len(labels) or not np.isin(languages, tuple(LANGUAGES)).all():
        raise ValueError("unexpected validation language metadata")
    results = {}
    for code, name in LANGUAGES.items():
        mask = languages == code
        results[name] = binary_metrics(
            labels[mask],
            probabilities[mask] if probabilities is not None else None,
            losses[mask] if losses is not None else None,
            threshold,
            hard_predictions=hard_predictions[mask]
            if hard_predictions is not None
            else None,
        )
    return results
