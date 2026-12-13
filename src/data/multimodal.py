"""Strict call-ID joins for frozen multimodal manifests."""

import json
from pathlib import Path

from src.data.splits import canonical, config, digest, load_rows, read_manifests


def frozen_samples(root, cfg):
    """Join the checked annotation and manifests without reading transcript sidecars."""
    source = root / cfg["dataset_path"]
    directory = root / cfg["output_dir"]
    metadata = json.loads(
        (directory / "split_metadata.json").read_text(encoding="utf-8")
    )
    if any(metadata[k] != cfg[k] for k in ("dataset_version", "split_version")):
        raise ValueError("unexpected frozen dataset or split version")
    if metadata["dataset_sha256"] != digest(source.read_bytes()) or metadata[
        "config_sha256"
    ] != digest(canonical(cfg)):
        raise ValueError("stale frozen split identity")
    rows = load_rows(source, cfg)
    manifests = read_manifests(directory)
    ids = [i for values in manifests.values() for i in values]
    if len(ids) != len(set(ids)) or set(ids) != {r[cfg["id_column"]] for r in rows}:
        raise ValueError("invalid frozen manifest membership")
    by_id = {r[cfg["id_column"]]: r for r in rows}
    result = {}
    for partition, values in manifests.items():
        if not values or len(values) != metadata["actual_sizes"][partition]:
            raise ValueError("invalid partition size")
        if (
            digest((directory / f"{partition}_ids.csv").read_bytes())
            != metadata["manifest_sha256"][partition]
        ):
            raise ValueError("modified frozen manifest")
        samples = []
        for sample_id in values:
            if (
                Path(sample_id).name != sample_id
                or "/" in sample_id
                or "\\" in sample_id
            ):
                raise ValueError("invalid call identifier")
            row = by_id[sample_id]
            if row[cfg["target_column"]] not in {"fraudulent", "legitimate"}:
                raise ValueError("unsupported label")
            audio = source.parent / row[cfg["audio_column"]]
            if audio.stem != sample_id:
                raise ValueError("text/audio call identity mismatch")
            samples.append(
                {
                    "id": sample_id,
                    "text": row[cfg["text_column"]],
                    "audio": audio,
                    "label": int(row[cfg["target_column"]] == "fraudulent"),
                    "language": row[cfg["language_column"]],
                    "partition": partition,
                }
            )
        result[partition] = samples
    return result


def calls(root, params):
    cfg = config(params)
    directory = (root / cfg["dataset_path"]).parent
    result = frozen_samples(root, cfg)
    for samples in result.values():
        for sample in samples:
            transcript = directory / "transcripts" / f"{sample['id']}.txt"
            if not transcript.is_file() or not transcript.resolve().is_relative_to(
                directory.resolve()
            ):
                raise ValueError("text/audio call identity mismatch")
            if transcript.read_text(encoding="utf-8").strip() != sample["text"].strip():
                raise ValueError("transcript file differs from annotation")
    return result
