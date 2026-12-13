"""Resolve the training protocol separately from feature extraction settings."""

import math
import os

import yaml

from src.models.multimodal import VARIANTS

EXPERIMENTS = {
    "pilot": "VishGuard/PilotExperiments",
    "controlled": "VishGuard/RQ1/FusionComparison",
    "diagnostic_shuffle": "VishGuard/Diagnostics",
}
FUTURE_EXPERIMENTS = (
    "VishGuard/FinalEvaluation",
    "VishGuard/ComparativeAnalysis",
)
SEEDS = (42, 123, 2024, 2025, 2026)
SHUFFLE_SEEDS = (101, 211, 307, 401, 503)


def required_modalities(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown model variant")
    if variant == "text_only":
        return ("text",)
    if variant == "audio_only":
        return ("audio",)
    return ("text", "audio")


def check_fields(mapping, expected):
    if not isinstance(mapping, dict) or set(mapping) != set(expected.split()):
        raise ValueError("unexpected or missing training protocol fields")


def number(value, key, low, high=math.inf, *, integer=False):
    valid_type = type(value) is int if integer else type(value) in (int, float)
    if not valid_type or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"invalid {key}")


def validate(config):
    check_fields(config, "model training evaluation experiment")
    model, train, evaluate, experiment = (
        config[key] for key in ("model", "training", "evaluation", "experiment")
    )
    check_fields(
        model,
        "variant projection_dim hidden_dims dropout attention_heads attention_ff_dim",
    )
    required_modalities(model["variant"])
    for key in ("projection_dim", "attention_heads", "attention_ff_dim"):
        number(model[key], key, 1, integer=True)
    if not isinstance(model["hidden_dims"], list) or len(model["hidden_dims"]) != 2:
        raise ValueError("expected two hidden_dims")
    for width in model["hidden_dims"]:
        number(width, "hidden_dims", 1, integer=True)
    number(model["dropout"], "dropout", 0, 1)
    if (
        model["variant"] == "cross_attention"
        and model["projection_dim"] % model["attention_heads"]
    ):
        raise ValueError("projection_dim must be divisible by attention_heads")
    check_fields(
        train,
        "device cpu_fallback precision seed deterministic batch_size max_epochs optimizer "
        "learning_rate weight_decay loss positive_weight gradient_clip_norm patience monitor "
        "improvement_tolerance scheduler num_workers train_partition shuffle_train",
    )
    check_fields(
        evaluate,
        "partition shuffle threshold attention_batches save_private_predictions",
    )
    shuffled = (
        isinstance(experiment, dict)
        and experiment.get("protocol") == "diagnostic_shuffle"
    )
    check_fields(experiment, "protocol shuffle_seed" if shuffled else "protocol")
    if shuffled and (
        model["variant"] != "concat"
        or type(experiment["shuffle_seed"]) is not int
        or experiment["shuffle_seed"] not in SHUFFLE_SEEDS
    ):
        raise ValueError(
            "shuffled controls require concat and a predefined shuffle seed"
        )
    for block, expected in (
        (
            train,
            {
                "cpu_fallback": False,
                "precision": "float32",
                "optimizer": "AdamW",
                "loss": "BCEWithLogitsLoss",
                "monitor": "macro_f1",
                "train_partition": "train",
                "shuffle_train": True,
            },
        ),
        (evaluate, {"partition": "val", "shuffle": False, "threshold": 0.5}),
    ):
        for key, value in expected.items():
            if type(block[key]) is not type(value) or block[key] != value:
                raise ValueError(f"unsupported {key}")
    for key, value in (
        ("deterministic", train["deterministic"]),
        ("save_private_predictions", evaluate["save_private_predictions"]),
    ):
        if type(value) is not bool:
            raise ValueError(f"{key} must be boolean")
    if train["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if train["scheduler"] not in ("disabled", "cosine"):
        raise ValueError("scheduler must be disabled or cosine")
    for key, low, high in (
        ("seed", 0, 2**32 - 1),
        ("batch_size", 1, 2139),
        ("max_epochs", 1, 10000),
        ("patience", 1, 10000),
        ("num_workers", 0, 32),
    ):
        number(train[key], key, low, high, integer=True)
    for key, low, high in (
        ("learning_rate", 1e-15, math.inf),
        ("weight_decay", 0, math.inf),
        ("gradient_clip_norm", 1e-15, math.inf),
        ("improvement_tolerance", 0, 0.1),
    ):
        number(train[key], key, low, high)
    if train["positive_weight"] is not None:
        number(train["positive_weight"], "positive_weight", 1e-15)
    number(evaluate["attention_batches"], "attention_batches", 0, 4, integer=True)
    if experiment["protocol"] not in tuple(EXPERIMENTS):
        raise ValueError("unsupported experiment protocol")
    if experiment["protocol"] == "controlled" and train["seed"] not in SEEDS:
        raise ValueError("controlled experiments require a planned seed")
    return config


def load_config(path, *, architecture=None, seed=None, protocol=None):
    raw = yaml.safe_load(path.read_bytes())
    keys = ("model", "training", "evaluation", "experiment")
    if not isinstance(raw, dict) or any(
        key not in raw or not isinstance(raw[key], dict) for key in keys
    ):
        raise ValueError("missing or invalid training configuration")
    config = {key: raw[key].copy() for key in keys}
    for block, key, value in (
        ("model", "variant", architecture),
        ("training", "seed", seed),
        ("experiment", "protocol", protocol),
    ):
        if value is not None:
            config[block][key] = value
    return validate(config)


def authorize(command, execute):
    if command in {"train", "resume", "validate"} and (
        not execute or os.environ.get("VISHGUARD_TRAIN_EXECUTE") != "1"
    ):
        raise ValueError(f"{command} requires --execute and VISHGUARD_TRAIN_EXECUTE=1")
    if command in {
        "baseline",
        "export",
        "diagnostic_shuffle",
        "similarity_log",
        "zero_update",
        "fixed_epoch_shuffled_labels",
    } and (not execute or os.environ.get("VISHGUARD_DIAGNOSTIC_EXECUTE") != "1"):
        raise ValueError(
            f"{command} requires --execute and VISHGUARD_DIAGNOSTIC_EXECUTE=1"
        )
