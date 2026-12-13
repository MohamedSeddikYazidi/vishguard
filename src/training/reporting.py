"""Render aggregate reports and compare explicitly selected completed runs."""

import json
from collections import defaultdict
from itertools import combinations
from statistics import mean, stdev

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.training.checkpoint import write_json

COMPARISON_METRICS = (
    "macro_f1",
    "fraud_precision",
    "fraud_recall",
    "roc_auc",
    "average_precision",
)


def render_reports(directory, history, validation, predictions):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def save(figure, name):
        try:
            figure.tight_layout()
            figure.savefig(directory / f"{name}.png", dpi=140)
        finally:
            plt.close(figure)

    if history:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for axis, metric in zip(axes, ("loss", "macro_f1"), strict=True):
            for partition in ("train", "val"):
                axis.plot(
                    [row["epoch"] for row in history],
                    [row[partition]["metrics"][metric] for row in history],
                    label=partition,
                )
            axis.set(xlabel="Epoch", ylabel=metric)
            axis.legend()
        save(fig, "learning_curves")

    cm = validation["confusion_matrix"]
    counts = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, axis = plt.subplots()
    axis.imshow(counts, cmap="Blues")
    for (row, col), value in np.ndenumerate(counts):
        axis.text(
            col,
            row,
            str(value),
            ha="center",
            va="center",
            color="white" if value > counts.max() / 2 else "black",
        )
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Legitimate", "Fraudulent"],
        yticklabels=["Legitimate", "Fraudulent"],
        xlabel="Predicted",
        ylabel="Observed",
    )
    save(fig, "confusion_matrix")

    labels, probabilities = predictions["labels"], predictions["probabilities"]
    write_json(directory / "per_language.json", validation["languages"])
    if probabilities is None:
        return
    if len(np.unique(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        for name, x, y, xlabel, ylabel in (
            ("roc", fpr, tpr, "False positive rate", "True positive rate"),
            ("precision_recall", recall, precision, "Recall", "Precision"),
        ):
            fig, axis = plt.subplots()
            axis.plot(x, y)
            axis.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
            save(fig, name)
    observed, predicted = calibration_curve(labels, probabilities, n_bins=10)
    fig, axis = plt.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.plot(predicted, observed, marker="o")
    axis.set(
        xlabel="Mean predicted fraud probability", ylabel="Observed fraud fraction"
    )
    save(fig, "calibration")


def compare(paths, *, separate_protocols=False):
    groups = defaultdict(list)
    for path in paths:
        summary = json.loads((path / "summary.json").read_bytes())
        if summary["status"] != "FINISHED":
            raise ValueError("comparison requires completed runs")
        groups[summary["protocol_sha256"]].append(summary)
    if len(groups) > 1 and not separate_protocols:
        raise ValueError(
            "incompatible protocols; select compatible runs or explicitly separate protocols"
        )
    return {protocol: _compare_group(runs) for protocol, runs in groups.items()}


def _compare_group(runs):
    caches, seen, per_architecture, rows = {}, set(), defaultdict(dict), []
    for run in runs:
        architecture, seed = run["architecture"], run["seed"]
        if (architecture, seed) in seen:
            raise ValueError("duplicate architecture and seed; select one attempt")
        seen.add((architecture, seed))
        for partition, modalities in run["cache_fingerprints"].items():
            for modality, fingerprint in modalities.items():
                if caches.setdefault((partition, modality), fingerprint) != fingerprint:
                    raise ValueError("incompatible feature-cache fingerprints")
        values = {key: run["validation"]["metrics"][key] for key in COMPARISON_METRICS}
        per_architecture[architecture][seed] = values
        rows.append(
            {
                **{
                    key: run[key]
                    for key in (
                        "run_id",
                        "architecture",
                        "seed",
                        "best_epoch",
                        "training_seconds",
                        "peak_allocated_bytes",
                        "peak_reserved_bytes",
                        "parameters",
                        "config_sha256",
                    )
                },
                **values,
            }
        )
    rows.sort(key=lambda row: (row["architecture"], row["seed"]))

    def stats(samples):
        values = [sample for sample in samples if sample is not None]
        return {
            "n": len(values),
            "mean": mean(values) if values else None,
            "sample_std": stdev(values) if len(values) > 1 else None,
        }

    aggregate = {
        architecture: {
            key: stats([metrics[key] for metrics in outcomes.values()])
            for key in COMPARISON_METRICS
        }
        for architecture, outcomes in sorted(per_architecture.items())
    }
    pairs = []
    for left, right in combinations(sorted(per_architecture), 2):
        lset, rset = per_architecture[left], per_architecture[right]
        shared = sorted(lset.keys() & rset.keys())
        differences = {
            str(seed): {
                key: lset[seed][key] - rset[seed][key]
                if lset[seed][key] is not None and rset[seed][key] is not None
                else None
                for key in COMPARISON_METRICS
            }
            for seed in shared
        }
        pairs.append(
            {
                "left": left,
                "right": right,
                "shared_seeds": shared,
                "left_minus_right": differences,
                "aggregate": {
                    key: stats([row[key] for row in differences.values()])
                    for key in COMPARISON_METRICS
                },
            }
        )
    return {"runs": rows, "by_architecture": aggregate, "paired": pairs}
