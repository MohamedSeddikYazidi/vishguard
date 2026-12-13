"""Independent sampling streams and epoch-boundary random state."""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cached_features import collate_features


def device_for(training):
    if training["device"] == "cuda":
        if training["deterministic"]:
            supported = (":4096:8", ":16:8")
            if (
                torch.cuda.is_initialized()
                and os.getenv("CUBLAS_WORKSPACE_CONFIG") not in supported
            ):
                raise RuntimeError(
                    "configure deterministic cuBLAS before CUDA initialization"
                )
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", supported[0])
            if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in supported:
                raise ValueError("unsupported deterministic CUBLAS_WORKSPACE_CONFIG")
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA device is unavailable")
    return torch.device(training["device"])


def seed_execution(training, device):
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    deterministic = training["deterministic"]
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(dataset, training, *, shuffle):
    return DataLoader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=shuffle,
        num_workers=training["num_workers"],
        collate_fn=collate_features,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(training["seed"] + int(not shuffle)),
    )


def rng_state(device, loaders):
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "loaders": {
            name: value.generator.get_state() for name, value in loaders.items()
        },
    }


def restore_rng(state, device, loaders):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state(
        (
            algorithm,
            np.array(keys, dtype=np.uint32),
            position,
            has_gauss,
            cached_gaussian,
        )
    )
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    for name, value in loaders.items():
        value.generator.set_state(state["loaders"][name])
