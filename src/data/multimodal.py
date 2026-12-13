"""Strict call-ID joins for frozen multimodal manifests."""

import csv
import io
import json
import re
from pathlib import Path

from src.data.splits import canonical, config, digest, load_rows, read_manifests


def _selected_rows(raw, id_column, selected):
    """Identify array objects by ID and decode only selected records."""
    tokens = re.compile(rb'"(?:[^"\\]|\\.)*"|[\[\]{}]')
    selected_keys = {
        json.dumps(identifier, ensure_ascii=ascii_only).encode("utf-8")
        for identifier in selected
        for ascii_only in (False, True)
    }
    id_key = re.compile(
        re.escape(json.dumps(id_column).encode()) + rb'\s*:\s*("(?:[^"\\]|\\.)*")'
    )
    depth = 0
    rows = []
    for match in tokens.finditer(raw):
        token = match[0]
        if token in (b"[", b"{"):
            if depth == 1 and token == b"{":
                start = match.start()
            depth += 1
        elif token in (b"]", b"}"):
            depth -= 1
            if depth == 1 and token == b"}":
                key = id_key.search(raw, start, match.end())
                if key and key[1] in selected_keys:
                    rows.append(json.loads(raw[start : match.end()]))
    return rows


def frozen_samples(root, cfg, *, partitions=None):
    """Join the checked annotation and manifests without reading transcript sidecars."""
    source = root / cfg["dataset_path"]
    directory = root / cfg["output_dir"]
    metadata = json.loads(
        (directory / "split_metadata.json").read_text(encoding="utf-8")
    )
    if any(metadata[k] != cfg[k] for k in ("dataset_version", "split_version")):
        raise ValueError("unexpected frozen dataset or split version")
    raw = source.read_bytes()
    if metadata["dataset_sha256"] != digest(raw) or metadata["config_sha256"] != digest(
        canonical(cfg)
    ):
        raise ValueError("stale frozen split identity")
    if partitions is None:
        manifests = read_manifests(directory)
        rows = load_rows(source, cfg)
    else:
        if not partitions or not set(partitions) <= {"train", "val"}:
            raise ValueError("development sample joins accept only train and val")
        manifests = {}
        for partition in partitions:
            content = (directory / f"{partition}_ids.csv").read_bytes()
            reader = csv.DictReader(io.StringIO(content.decode("utf-8")))
            if reader.fieldnames != ["sample_id"]:
                raise ValueError("invalid manifest schema")
            manifests[partition] = [row["sample_id"] for row in reader]
        rows = _selected_rows(raw, cfg["id_column"], set().union(*manifests.values()))
    ids = [i for values in manifests.values() for i in values]
    if (
        len(ids) != len(set(ids))
        or len(rows) != len(ids)
        or set(ids) != {r[cfg["id_column"]] for r in rows}
    ):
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
            audio_value = Path(row[cfg["audio_column"]])
            audio = source.parent / audio_value
            if (
                audio_value.is_absolute()
                or audio_value.drive
                or not audio.resolve().is_relative_to(source.parent.resolve())
                or audio.stem != sample_id
            ):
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
