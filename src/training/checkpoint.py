"""Atomic local checkpoints and deterministic validation-based selection."""

import json
import os
import re
import tempfile
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from src.features.extract import file_hash

RUN_ID = re.compile(r"[a-z_]+-[0-9]+-[0-9a-f]{12}-[0-9a-f]{32}")


def check_run_id(run_id):
    if not isinstance(run_id, str) or RUN_ID.fullmatch(run_id) is None:
        raise ValueError("invalid training run identity")
    return run_id


@contextmanager
def lease(directory):
    """An OS lock permits recovery after a process exits without cleanup."""
    with (directory / ".lease").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("training run is already in use") from exc
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("training run is already in use") from exc
        yield


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = type(path)(stream.name)
    try:
        writer(temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(
        path,
        lambda target: target.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        ),
    )


def selection(previous, epoch, values, tolerance):
    score, loss = values["macro_f1"], values["loss"]
    if score is None:
        raise ValueError("early stopping requires validation support for both classes")
    improved = previous is None or score > previous["macro_f1"] + tolerance
    if previous is not None and abs(score - previous["macro_f1"]) <= tolerance:
        improved = loss < previous["loss"] - tolerance
    if improved:
        return {"epoch": epoch, "macro_f1": score, "loss": loss, "counter": 0}, True
    return {**previous, "counter": previous["counter"] + 1}, False


def save_best(directory, model, epoch):
    path = directory / f"best-{epoch}.safetensors"
    atomic_write(
        path,
        lambda target: save_file(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            target,
        ),
    )
    return file_hash(path)


def best_path(directory, best):
    path = directory / f"best-{best['epoch']}.safetensors"
    if not path.is_file() or file_hash(path) != best["weights_sha256"]:
        raise ValueError("best model weights are missing or changed")
    return path


def restore_best(directory, model, best, device):
    model.load_state_dict(load_file(best_path(directory, best), device=str(device)))


def save_latest(directory, state):
    atomic_write(directory / "latest.pt", lambda target: torch.save(state, target))


def read_latest(directory, identity):
    path = directory / "latest.pt"
    if (
        not path.is_file()
        or path.is_symlink()
        or path.resolve().parent != directory.resolve()
    ):
        raise ValueError("no trusted local training checkpoint")
    # All checkpoint fields are primitive containers and tensors. Keep the
    # restricted unpickler enabled even for checkpoints in our local workspace.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or state.get("format") != 1
        or state.get("identity") != identity
    ):
        raise ValueError(
            "incompatible checkpoint architecture, configuration, environment or data"
        )
    if (
        state["epoch"] < 1
        or len(state["history"]) != state["epoch"]
        or not 1 <= state["best"]["epoch"] <= state["epoch"]
    ):
        raise ValueError("invalid epoch-boundary checkpoint")
    best_path(directory, state["best"])
    return state
