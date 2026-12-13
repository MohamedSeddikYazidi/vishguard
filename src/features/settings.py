"""Validate the supported Phase 1 protocol before loading a model."""

import re
from pathlib import Path

import yaml

from src.data.splits import config

MODELS = {
    "text": (
        "FacebookAI/xlm-roberta-base",
        "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
        768,
    ),
    "audio": (
        "facebook/wav2vec2-xls-r-300m",
        "1a640f32ac3e39899438a2931f9924c02f080a54",
        1024,
    ),
}


def fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError("unexpected or missing Phase 1 configuration fields")


def literal(value, expected):
    if type(value) is not type(expected) or value != expected:
        raise ValueError("unsupported Phase 1 setting")


def settings(path):
    split = config(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["multimodal"]
    fields(
        cfg,
        "dataset_version split_version cache_version output_dir text audio extraction tracking disk_preflight",
    )
    for key, expected in {
        "dataset_version": "v1",
        "split_version": "v2",
        "cache_version": "v1",
        "output_dir": "artifacts/features/v1",
    }.items():
        literal(cfg[key], expected)
    for key in ("dataset_version", "split_version"):
        literal(split[key], cfg[key])
    options = {
        "text": {"maximum_tokens": 512, "overlap": 64},
        "audio": {
            "sampling_rate": 16000,
            "channel_policy": "arithmetic_mean",
            "chunk_seconds": 20,
            "overlap_seconds": 2,
        },
    }
    for modality, (model, revision, width) in MODELS.items():
        expected = dict(
            model_id=model,
            revision=revision,
            hidden_dimension=width,
            frozen=True,
            **options[modality],
        )
        fields(cfg[modality], " ".join(expected))
        for key, value in expected.items():
            literal(cfg[modality][key], value)
    defaults = {
        "device": "cuda",
        "cpu_fallback": False,
        "precision": "float32",
        "storage_dtype": "float32",
        "audio_batch_size": 1,
        "maximum_positions": 128,
        "compression": "contiguous_mean",
    }
    extract = cfg["extraction"]
    fields(
        extract,
        " ".join(defaults) + " text_batch_size seed shard_size production_approved",
    )
    for key, value in defaults.items():
        literal(extract[key], value)
    for key, low, high in (
        ("text_batch_size", 1, 16),
        ("seed", 0, 2**32 - 1),
        ("shard_size", 1, 128),
    ):
        if type(extract[key]) is not int or not low <= extract[key] <= high:
            raise ValueError(f"invalid {key}")
    if type(extract["production_approved"]) is not bool:
        raise ValueError("production_approved must be boolean")
    tracking = cfg["tracking"]
    fields(tracking, "enabled uri experiment")
    literal(tracking["enabled"], True)
    literal(tracking["experiment"], "VishGuard/FeatureExtraction")
    uri = tracking["uri"]
    if not isinstance(uri, str) or not re.fullmatch(
        r"sqlite:///mlruns-local/[a-zA-Z0-9_.-]+\.db", uri
    ):
        raise ValueError("tracking requires a local SQLite database under mlruns-local")
    policy = cfg["disk_preflight"]
    fields(policy, "reserve_mib margin_percent")
    for key, maximum in (("reserve_mib", 1024**2), ("margin_percent", 100)):
        if type(policy[key]) is not int or not 0 <= policy[key] <= maximum:
            raise ValueError(f"invalid disk_preflight {key}")
    return cfg, split


def directories(root, cfg, modality, partition, smoke):
    relative = Path(cfg["output_dir"])
    base = root / ("artifacts/feature-smoke/v1" if smoke else relative)
    stage = (
        root
        / "artifacts/feature-staging"
        / cfg["cache_version"]
        / ("smoke" if smoke else "production")
    )
    return base / modality / partition, stage / modality / partition
