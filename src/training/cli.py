"""Inspect or explicitly execute the shared development training protocol."""

import argparse
import json
import sys
from pathlib import Path
from shutil import disk_usage

import psutil
import torch

from src.data.splits import ROOT
from src.features.settings import settings
from src.models.multimodal import VARIANTS, build_model
from src.training.config import authorize, load_config
from src.training.provenance import environment
from src.training.reporting import compare
from src.training.reproducibility import device_for, seed_execution
from src.training.runner import execute, model_summary, plan


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    tasks = command.add_subparsers(dest="command", required=True)
    for name in (
        "config-check",
        "plan",
        "preflight",
        "model-summary",
        "train",
        "resume",
        "validate",
    ):
        task = tasks.add_parser(name, aliases=["dry-run"] if name == "plan" else [])
        task.add_argument("--architecture", choices=VARIANTS)
        task.add_argument("--seed", type=int)
        task.add_argument("--protocol", choices=("pilot", "controlled"))
        if name in {"train", "resume"}:
            task.add_argument(
                "--private-predictions",
                action=argparse.BooleanOptionalAction,
                default=None,
            )
        if name in {"train", "resume", "validate"}:
            task.add_argument("--execute", action="store_true")
        if name in {"resume", "validate"}:
            task.add_argument("--run-id", required=True)
    comparison = tasks.add_parser("compare")
    comparison.add_argument("runs", nargs="+", type=Path)
    comparison.add_argument("--separate-protocols", action="store_true")
    return command


def dispatch(args):
    if args.command == "compare":
        return compare(args.runs, separate_protocols=args.separate_protocols)
    authorize(args.command, getattr(args, "execute", False))
    params = ROOT / "params.yaml"
    config = load_config(
        params, architecture=args.architecture, seed=args.seed, protocol=args.protocol
    )
    if getattr(args, "private_predictions", None) is not None:
        config["evaluation"]["save_private_predictions"] = args.private_predictions
    if args.command in {"train", "resume", "validate"}:
        return execute(
            ROOT,
            config,
            command=args.command,
            execute_flag=args.execute,
            run_id=getattr(args, "run_id", None),
        )
    if args.command == "model-summary":
        return model_summary(config, build_model(config["model"]))
    device = device_for(config["training"])
    if args.command == "config-check":
        settings(params)
        return {"configuration": "valid", "device": str(device)}
    if args.command == "preflight":
        seed_execution(config["training"], device)
        values = torch.ones((32, 32), device=device)
        if (values @ values).sum().item() != 32768:
            raise RuntimeError("unexpected synthetic device preflight result")
        summary = {
            "device": str(device),
            "environment": environment(device),
            "disk_free_bytes": disk_usage(ROOT).free,
            "ram_available_bytes": psutil.virtual_memory().available,
            "synthetic_matmul": "passed",
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            free, total = torch.cuda.mem_get_info(device)
            summary.update(vram_free_bytes=free, vram_total_bytes=total)
        return summary
    return plan(ROOT, config, device)


def main():
    command = parser()
    args = command.parse_args()
    try:
        result = dispatch(args)
    except KeyboardInterrupt:
        command.exit(130, "experiment interrupted\n")
    except (ValueError, RuntimeError) as exc:
        if args.command in {"train", "resume", "validate"} and getattr(
            args, "execute", False
        ):
            from os import getenv

            if getenv("VISHGUARD_TRAIN_EXECUTE") == "1":
                # Framework and backend exception text can contain sensitive paths or URI details.
                message = str(exc)
                if "deterministic" in message.lower():
                    command.exit(
                        1,
                        "execution failed under the configured deterministic protocol\n",
                    )
                if message in {
                    "nonfinite logits",
                    "expected finite unreduced BCE loss for every sample",
                    "incompatible checkpoint architecture, configuration, environment or data",
                    "no trusted local training checkpoint",
                    "best model weights are missing or changed",
                    "training run is already complete",
                    "training run is already in use",
                    "requested CUDA device is unavailable",
                }:
                    command.exit(1, f"{message}\n")
                if "total norm" in message.lower() and "non-finite" in message.lower():
                    command.exit(
                        1, "nonfinite gradients detected before the optimizer update\n"
                    )
                command.exit(
                    1,
                    f"experiment failed ({type(exc).__name__}); check local run state and MLflow failure phase\n",
                )
        command.exit(1, f"{exc}\n")
    except Exception as exc:  # noqa: BLE001 - sanitize errors at the CLI boundary
        command.exit(1, f"operation failed ({type(exc).__name__})\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
