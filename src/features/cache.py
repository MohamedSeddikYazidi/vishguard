"""Atomic safetensors shards with a checksum-verified completion record."""

import json
import os

import numpy as np

from src.data.splits import canonical, digest


def write_shard(directory, name, tensors, identity, positions=None):
    from safetensors.numpy import save_file

    if not tensors or any(
        v.ndim != 2 or not len(v) or not np.isfinite(v).all() for v in tensors.values()
    ):
        raise ValueError("invalid cache tensors")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}.safetensors"
    temporary = target.with_suffix(".tmp")
    save_file(
        {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}, str(temporary)
    )
    os.replace(temporary, target)
    record = {
        "identity": identity,
        "sha256": digest(target.read_bytes()),
        "positions": positions,
        "shapes": {k: list(v.shape) for k, v in tensors.items()},
    }
    metadata = target.with_suffix(".json")
    temporary = metadata.with_suffix(".tmp")
    temporary.write_bytes(canonical(record))
    os.replace(temporary, metadata)
    return record


def read_shard(directory, name, identity):
    from safetensors.numpy import load_file

    target = directory / f"{name}.safetensors"
    metadata = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["identity"] != identity or metadata["sha256"] != digest(
        target.read_bytes()
    ):
        raise ValueError("stale or corrupt shard")
    tensors = load_file(str(target))
    if {k: list(v.shape) for k, v in tensors.items()} != metadata["shapes"]:
        raise ValueError("cache shape mismatch")
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in tensors.values()):
        raise ValueError("invalid cache tensor")
    return tensors
