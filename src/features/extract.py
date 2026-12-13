"""Partition extraction, validation and resumable publication."""

import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from itertools import pairwise

import numpy as np
from filelock import FileLock

from src.data.splits import canonical, digest
from src.features.cache import read_shard, write_shard
from src.features.encoders import load_encoder
from src.features.operations import Timings
from src.features.sequences import compress
from src.tracking.local import resources, tracking

LEGACY_SOURCE = {
    "encoders.py": "ea4bc1504f77d46939e5b7651a5d0b0cdae4b78c3a4088fcd6f2fa078ec462b9",
    "sequences.py": "eab6206ef031f66c8140d4c2514f90bb28c96f0d954004082e15dfdee1d1b9dc",
    "extract.py": "d682b211c5c2e159f2b1877c88e8f96978b3540e51a5ae3566375871c491418d",
    "cache.py": "442d00ea9f8992d2ddb12366ea0be1a734e76af9918b007793d0a98c0d295958",
}
# This reviewed encoder revision changes timing and when the model is moved to CUDA.
TIMED_SOURCE = {
    "encoders.py": "773e1a6acbdd4bbd1276c559948af69d6c0e5ae5f9912fc7271deb26551a3e63",
    "sequences.py": LEGACY_SOURCE["sequences.py"],
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(root, cfg, split, modality, partition, smoke):
    directory = root / split["output_dir"]
    metadata = json.loads(
        (directory / "split_metadata.json").read_text(encoding="utf-8")
    )
    software = {
        name: version(name)
        for name in (
            "numpy",
            "scipy",
            "torch",
            "transformers",
            "tokenizers",
            "soundfile",
            "safetensors",
        )
    }
    source = {
        name: file_hash(root / "src/features" / name)
        for name in ("encoders.py", "sequences.py")
    }
    extract = {
        k: v
        for k, v in cfg["extraction"].items()
        if k
        not in {
            "production_approved",
            f"{'audio' if modality == 'text' else 'text'}_batch_size",
        }
    }
    return {
        "dataset_version": cfg["dataset_version"],
        "dataset_sha256": metadata["dataset_sha256"],
        "split_version": cfg["split_version"],
        "manifest_sha256": metadata["manifest_sha256"],
        "modality": modality,
        "partition": partition,
        "smoke": smoke,
        "cache_version": cfg["cache_version"],
        "encoder": cfg[modality],
        "extraction": extract,
        "software": software,
        "python": platform.python_version(),
        "source": source,
    }


def shard_specs(samples, origin):
    size = origin["extraction"]["shard_size"]
    for offset in range(0, len(samples), size):
        batch = samples[offset : offset + size]
        checks = {}
        for sample in batch:
            checks[sample["id"]] = (
                digest(sample["text"].encode("utf-8"))
                if origin["modality"] == "text"
                else file_hash(sample["audio"])
            )
        yield (
            f"{offset // size:05d}",
            batch,
            {"origin": origin, "source_sha256": checks},
        )


def inspect_shard(directory, name, expected):
    tensors = read_shard(directory, name, expected)
    record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    origin = expected["origin"]
    width = origin["encoder"]["hidden_dimension"]
    maximum = origin["extraction"]["maximum_positions"]
    positions = record["positions"]
    if set(tensors) != set(expected["source_sha256"]) or set(positions) != set(tensors):
        raise ValueError("invalid cache membership")
    for key, values in tensors.items():
        info = positions[key]
        n = min(info["original_length"], maximum)
        edges = np.linspace(0, info["original_length"], n + 1, dtype=int).tolist()
        regions = [list(pair) for pair in pairwise(edges)]
        if (
            not n
            or values.shape != (n, width)
            or info["compressed_length"] != n
            or info["regions"] != regions
            or info["chunks"] < 1
        ):
            raise ValueError("invalid cache sequence metadata")
    return record


def validate_cache(directory, specs, origin, require_index=True):
    shards = {}
    if require_index and specs and origin.get("source") == TIMED_SOURCE:
        first = json.loads(
            (directory / f"{specs[0][0]}.json").read_text(encoding="utf-8")
        )
        previous = first["identity"]["origin"]
        if previous.get("source") == LEGACY_SOURCE:
            normalized = {k: v for k, v in previous.items() if k != "lock_sha256"}
            normalized["source"] = TIMED_SOURCE
            normalized["software"] = {
                k: v for k, v in previous["software"].items() if k != "mlflow"
            }
            if normalized != origin:
                raise ValueError("stale legacy feature identity")
            origin = previous
            specs = [
                (name, batch, {**expected, "origin": previous})
                for name, batch, expected in specs
            ]
    for name, _, expected in specs:
        record = inspect_shard(directory, name, expected)
        shards[name] = record["sha256"]
    index = {
        "fingerprint": digest(canonical(origin)),
        "shards": shards,
        "calls": sum(len(batch) for _, batch, _ in specs),
    }
    names = {f"{name}.{ext}" for name in shards for ext in ("json", "safetensors")}
    if require_index:
        names.add("index.json")
        if json.loads((directory / "index.json").read_text(encoding="utf-8")) != index:
            raise ValueError("invalid completion index")
    if {path.name for path in directory.iterdir()} != names:
        raise ValueError("unexpected cache files")
    return index


def run_extraction(
    root,
    final,
    stage,
    specs,
    origin,
    tracking_cfg,
    factory=load_encoder,
    *,
    started=None,
    disk_report=None,
):
    import mlflow
    import torch

    stage.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(stage.with_suffix(".lock")), timeout=0):
        if final.exists():
            return validate_cache(final, specs, origin)
        stage.mkdir(exist_ok=True)
        # A failed publish can leave a valid completion index in staging.
        (stage / "index.json").unlink(missing_ok=True)
        started = time.monotonic() if started is None else started
        timing = Timings()
        encode = None
        processed = chunks = reused = completed = 0
        new_calls = new_chunks = 0
        failed_samples = 0
        lengths = {"original_length": [], "compressed_length": []}
        gpu = torch.cuda.is_available()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        with tracking(
            tracking_cfg["uri"],
            tracking_cfg["experiment"],
            f"{origin['modality']}/{origin['partition']}/{'smoke' if origin['smoke'] else 'production'}",
        ) as run:

            def git(*args):
                return subprocess.run(
                    ["git", *args],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()

            mlflow.log_params(
                {
                    "git_commit": git("rev-parse", "HEAD"),
                    "git_branch": git("branch", "--show-current"),
                    "git_dirty": bool(git("status", "--porcelain")),
                    "dataset_sha256": origin["dataset_sha256"],
                    "split_version": origin["split_version"],
                    "manifest_sha256": canonical(origin["manifest_sha256"]).decode(),
                    "cache_sha256": digest(canonical(origin)),
                    "lock_sha256": file_hash(root / "uv.lock"),
                    "mlflow": version("mlflow"),
                    "config_sha256": digest(
                        canonical([origin["encoder"], origin["extraction"]])
                    ),
                    "python": origin["python"],
                    "cuda": torch.version.cuda or "unavailable",
                    "gpu": torch.cuda.get_device_name() if gpu else "unavailable",
                    "modality": origin["modality"],
                    "partition": origin["partition"],
                    "resume": any(stage.glob("*.json")),
                    **origin["software"],
                    **origin["encoder"],
                    **origin["extraction"],
                }
            )
            mlflow.log_dict(origin, "resolved.json")
            if disk_report is not None:
                mlflow.log_dict(disk_report, "disk-preflight.json")
            total = sum(len(batch) for _, batch, _ in specs)
            mlflow.log_dict(
                {
                    "selected_calls": total,
                    "partition": origin["partition"],
                    "dataset_sha256": origin["dataset_sha256"],
                },
                "dataset-summary.json",
            )
            try:
                for name, batch, expected in specs:
                    marker = stage / f"{name}.json"
                    if marker.exists():
                        with timing.measure("cache_validation"):
                            record = inspect_shard(stage, name, expected)
                        reused += 1
                    else:
                        if encode is None:
                            with timing.measure(
                                "model_loading", torch.cuda.synchronize if gpu else None
                            ):
                                encode = factory(
                                    origin["modality"],
                                    origin["encoder"],
                                    origin["extraction"],
                                    timing,
                                )
                        tensors, positions = {}, {}
                        for sample in batch:
                            try:
                                sequence, chunk_count = encode(sample)
                                if (
                                    sequence.ndim != 2
                                    or sequence.shape[1]
                                    != origin["encoder"]["hidden_dimension"]
                                ):
                                    raise ValueError("unexpected feature width")
                                with timing.measure("compression"):
                                    tensor, info = compress(
                                        sequence,
                                        origin["extraction"]["maximum_positions"],
                                    )
                            except Exception:
                                failed_samples += 1
                                raise
                            tensors[sample["id"]] = tensor
                            positions[sample["id"]] = {**info, "chunks": chunk_count}
                            new_calls += 1
                            new_chunks += chunk_count
                        with timing.measure("serialization"):
                            record = write_shard(
                                stage, name, tensors, expected, positions
                            )
                    completed += 1
                    processed += len(batch)
                    for item in record["positions"].values():
                        chunks += item["chunks"]
                        for key, values in lengths.items():
                            values.append(item[key])
                    elapsed = time.monotonic() - started
                    system = resources(stage, torch)
                    mlflow.log_metrics(
                        {
                            "calls": processed,
                            "expected_calls": total,
                            "chunks": chunks,
                            "completed_shards": completed,
                            "reused_shards": reused,
                            "completion_pct": 100 * processed / total,
                            "seconds": elapsed,
                            "end_to_end_new_calls_per_second": new_calls
                            / max(elapsed, 0.001),
                            **system,
                        },
                        step=completed,
                    )
                with timing.measure("cache_validation"):
                    index = validate_cache(stage, specs, origin, require_index=False)
                stats = {
                    key: dict(
                        zip(
                            ("min", "median", "p95", "max"),
                            np.percentile(values, [0, 50, 95, 100]).tolist(),
                        )
                    )
                    for key, values in lengths.items()
                }
                mlflow.log_dict({"index": index, "lengths": stats}, "extraction.json")
                mlflow.log_dict(
                    {"status": "passed", "calls": processed, "shards": completed},
                    "validation.json",
                )
                mlflow.log_dict(
                    {
                        "last_sample": system,
                        "unavailable": [
                            key
                            for key in (
                                "gpu_pct",
                                "gpu_temperature_c",
                                "vram_used_bytes",
                            )
                            if key not in system
                        ],
                    },
                    "resources.json",
                )
                with timing.measure("serialization"):
                    (stage / "index.json").write_bytes(canonical(index))
                total_seconds = time.monotonic() - started
                elapsed_metrics = {
                    f"{key}_seconds": value for key, value in timing.seconds.items()
                }
                inference_seconds = timing.seconds["inference"]
                if inference_seconds:
                    elapsed_metrics["inference_chunks_per_second"] = (
                        new_chunks / inference_seconds
                    )
                mlflow.log_metrics(
                    {
                        **elapsed_metrics,
                        "total_execution_seconds": total_seconds,
                        "new_calls": new_calls,
                        "new_chunks": new_chunks,
                        "end_to_end_new_calls_per_second": new_calls
                        / max(total_seconds, 0.001),
                        "validation_passed": 1,
                        "failed_samples": 0,
                        "cache_bytes": sum(p.stat().st_size for p in stage.iterdir()),
                    },
                    step=completed,
                )
                final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage, final)
                return index
            except (Exception, KeyboardInterrupt) as exc:
                mlflow.set_tag("failure_kind", type(exc).__name__)
                mlflow.set_tag("interrupted", isinstance(exc, KeyboardInterrupt))
                mlflow.log_metrics(
                    {"validation_passed": 0, "failed_samples": failed_samples}
                )
                # Keep backend errors and dataset details out of the UI and CLI.
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RuntimeError(
                    f"extraction stopped ({type(exc).__name__}), run {run.info.run_id}"
                ) from None
            finally:
                del encode
                if gpu:
                    torch.cuda.empty_cache()
