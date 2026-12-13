"""Fingerprint model inputs, implementation, and the execution environment."""

import os
import platform
from importlib.metadata import version
from subprocess import DEVNULL, PIPE, SubprocessError, run

import torch

from src.data.splits import canonical, digest
from src.features.extract import file_hash
from src.features.settings import MODELS


def fingerprint(value):
    return digest(canonical(value))


def git(root, *args):
    return run(
        ["git", *args], cwd=root, stdout=PIPE, check=True, text=True
    ).stdout.strip()


def environment(device):
    hardware = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        hardware.update(
            gpu=properties.name,
            gpu_memory_bytes=properties.total_memory,
            gpu_compute_capability=f"{properties.major}.{properties.minor}",
            cudnn=torch.backends.cudnn.version(),
            cuda=torch.version.cuda,
        )
        try:
            hardware["driver"] = run(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                stdout=PIPE,
                stderr=DEVNULL,
                check=True,
                text=True,
                timeout=3,
            ).stdout.strip()
        except (OSError, SubprocessError):
            pass
    return {
        "python": platform.python_version(),
        "hardware": hardware,
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "numpy",
                "scikit-learn",
                "safetensors",
                "mlflow",
                "dvc",
                "transformers",
                "matplotlib",
                "psutil",
            )
        },
    }


def source_fingerprints(root):
    paths = (
        *sorted((root / "src").rglob("*.py")),
        root / "pyproject.toml",
        root / ".python-version",
        root / "uv.lock",
    )
    return {path.relative_to(root).as_posix(): file_hash(path) for path in paths}


def execution_provenance(root, config, device, datasets, extraction, split):
    split_dir = root / split["output_dir"]
    data = {
        "dataset_version": split["dataset_version"],
        "dataset_sha256": file_hash(root / split["dataset_path"]),
        "split_version": split["split_version"],
        "split_files": {
            name: file_hash(split_dir / name)
            for name in ("train_ids.csv", "val_ids.csv", "split_metadata.json")
        },
        "cache_version": extraction["cache_version"],
        "caches": {
            name: dataset.cache_fingerprints for name, dataset in datasets.items()
        },
        "encoder_revisions": {
            modality: MODELS[modality][1]
            for modality in datasets["train"].cache_fingerprints
        },
    }
    source = source_fingerprints(root)
    system = environment(device)
    determinism = {
        "algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG")
        if device.type == "cuda"
        else None,
    }
    status = git(root, "status", "--porcelain")
    provenance = {
        "git_commit": git(root, "rev-parse", "HEAD"),
        "git_branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(status),
        "source_files": source,
        "uv_lock_sha256": source["uv.lock"],
        "environment": system,
        "determinism": determinism,
        "data": data,
    }
    dvc_rev = os.getenv("DVC_EXP_REV", "")
    if len(dvc_rev) in (40, 64) and all(char in "0123456789abcdef" for char in dvc_rev):
        provenance["dvc_exp_rev"] = dvc_rev
    # Only private prediction persistence can change. It has no effect on the model.
    compatible_evaluation = {**config["evaluation"], "save_private_predictions": False}
    identity = {
        "config_sha256": fingerprint({**config, "evaluation": compatible_evaluation}),
        "model_sha256": fingerprint(config["model"]),
        "architecture": config["model"]["variant"],
        "training_sha256": fingerprint(config["training"]),
        "data": data,
        "implementation_sha256": fingerprint(source),
        "environment_sha256": fingerprint(system),
        "determinism": determinism,
    }
    protocol = fingerprint(
        {
            "model": {k: v for k, v in config["model"].items() if k != "variant"},
            "training": {k: v for k, v in config["training"].items() if k != "seed"},
            "evaluation": compatible_evaluation,
            "experiment": {
                key: value
                for key, value in config["experiment"].items()
                if key != "shuffle_seed"
            },
            "data": {
                k: v
                for k, v in data.items()
                if k not in ("caches", "encoder_revisions")
            },
            "implementation": identity["implementation_sha256"],
            "environment": identity["environment_sha256"],
            "determinism": determinism,
        }
    )
    return provenance, identity, protocol
