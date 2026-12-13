"""Timing and free-space checks for extraction attempts."""

from collections import defaultdict
from contextlib import contextmanager
from shutil import disk_usage
from time import perf_counter


class Timings:
    def __init__(self):
        self.seconds = defaultdict(
            float,
            dict.fromkeys(
                (
                    "model_loading",
                    "preprocessing",
                    "inference",
                    "compression",
                    "serialization",
                    "cache_validation",
                ),
                0.0,
            ),
        )

    @contextmanager
    def measure(self, phase, sync=None):
        if sync is not None:
            sync()
        started = perf_counter()
        try:
            yield
        finally:
            if sync is not None:
                sync()
            self.seconds[phase] += perf_counter() - started


def disk_preflight(
    path, calls, width, positions, shard_size, policy, *, dvc_cache=None, enforce=True
):
    def existing(directory):
        return next(
            candidate
            for candidate in (directory, *directory.parents)
            if candidate.exists()
        )

    per_call = width * positions * 4
    tensors = calls * per_call
    # Reserve space for positions, checksums, index and safetensors headers.
    metadata = calls * (positions * 32 + 2048) + 65536
    shard_temp = min(calls, shard_size) * (per_call + positions * 32 + 2048)
    staging = tensors + metadata + shard_temp
    dvc = tensors + metadata if dvc_cache is not None else 0
    safety = policy["reserve_mib"] * 1024**2
    margin = policy["margin_percent"]

    def budget(amount):
        return (amount * (100 + margin) + 99) // 100 + safety

    output_volume = existing(path)
    cache_volume = existing(dvc_cache) if dvc_cache is not None else output_volume
    shared = output_volume.stat().st_dev == cache_volume.stat().st_dev
    required = budget(staging + dvc if shared else staging)
    free = disk_usage(output_volume).free
    cache_required = 0 if shared else budget(dvc)
    cache_free = disk_usage(cache_volume).free if not shared else free
    report = {
        "maximum_tensor_bytes": tensors,
        "metadata_budget_bytes": metadata,
        "temporary_shard_bytes": shard_temp,
        "dvc_copy_bytes": dvc,
        "output_required_bytes": required,
        "output_free_bytes": free,
        "separate_dvc_required_bytes": cache_required,
        "dvc_free_bytes": cache_free,
        "sufficient": free >= required and cache_free >= cache_required,
    }
    if enforce and not report["sufficient"]:
        raise ValueError(f"insufficient disk space for feature extraction: {report}")
    return report
