"""Plan, authorize and validate multimodal feature extraction."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from src.data.multimodal import calls
from src.data.splits import ROOT
from src.features.extract import identity, run_extraction, shard_specs, validate_cache
from src.features.operations import disk_preflight
from src.features.settings import directories, settings


def authorize(args, config):
    if args.command != "extract":
        return
    if args.smoke:
        if not args.authorize_smoke or args.execute or args.partition != "train":
            raise ValueError(
                "smoke inference requires --smoke --authorize-smoke and the train partition"
            )
        return
    if not args.execute or not (
        config["production_approved"] or os.getenv("VISHGUARD_FEATURE_EXECUTE") == "1"
    ):
        raise ValueError(
            "production requires --execute and VISHGUARD_FEATURE_EXECUTE=1 or configuration approval"
        )
    if args.partition == "test" and not args.authorize_test:
        raise ValueError("test extraction additionally requires --authorize-test")


def cuda_check():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    x = torch.ones((32, 32), device="cuda")
    if (x @ x).sum().item() != 32768:
        raise RuntimeError("unexpected CUDA result")
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "free_bytes": free,
        "total_bytes": total,
        "synthetic_matmul": "passed",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["plan", "cuda-check", "config-check", "extract", "validate"]
    )
    parser.add_argument(
        "--partition", choices=["train", "val", "test"], default="train"
    )
    parser.add_argument("--modality", choices=["text", "audio"], default="text")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--authorize-smoke", action="store_true")
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args()
    try:
        report = dispatch(args)
    except (ValueError, RuntimeError, OSError) as exc:
        # Path and decoder exceptions can contain source paths.
        if isinstance(exc, (ValueError, RuntimeError)):
            parser.exit(1, f"{exc}\n")
        parser.exit(1, f"operation failed ({type(exc).__name__})\n")
    print(json.dumps(report))


def dispatch(args):
    started = time.monotonic()
    if args.command == "cuda-check":
        return cuda_check()
    params = ROOT / "params.yaml"
    cfg, split = settings(params)
    if args.command == "config-check":
        return {"configuration": "valid"}
    authorize(args, cfg["extraction"])
    samples = calls(ROOT, params)[args.partition]
    if args.smoke:
        samples = samples[:2]
    final, stage = directories(ROOT, cfg, args.modality, args.partition, args.smoke)
    disk = None
    if args.command == "plan" or (args.command == "extract" and not final.exists()):
        cache = None
        if not args.smoke:
            result = subprocess.run(
                ["dvc", "cache", "dir"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            if result.returncode != 0 or not result.stdout.strip():
                raise ValueError(
                    "unable to locate the DVC cache for the disk preflight"
                )
            cache = ROOT / Path(result.stdout.strip())
        extract = cfg["extraction"]
        disk = disk_preflight(
            stage,
            len(samples),
            cfg[args.modality]["hidden_dimension"],
            extract["maximum_positions"],
            extract["shard_size"],
            cfg["disk_preflight"],
            dvc_cache=cache,
            enforce=args.command == "extract",
        )
    if args.command == "plan":
        return {
            "calls": len(samples),
            "partition": args.partition,
            "modality": args.modality,
            "device": cfg["extraction"]["device"],
            "output": final.relative_to(ROOT).as_posix(),
            "completed_cache_present": final.exists(),
            "staging_present": stage.exists(),
            "disk_preflight": disk,
        }
    origin = identity(ROOT, cfg, split, args.modality, args.partition, args.smoke)
    specs = list(shard_specs(samples, origin))
    if args.command == "validate":
        return validate_cache(final, specs, origin)
    return run_extraction(
        ROOT,
        final,
        stage,
        specs,
        origin,
        cfg["tracking"],
        started=started,
        disk_report=disk,
    )


if __name__ == "__main__":
    main()
