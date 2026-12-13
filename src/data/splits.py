"""Frozen call-level manifests for the VISHGUARD corpus."""

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("train", "val", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def config(path):
    value = yaml.safe_load(path.read_text(encoding="utf-8"))["split"]
    required = {
        "dataset_version",
        "dataset_path",
        "id_column",
        "target_column",
        "text_column",
        "audio_column",
        "language_column",
        "strategy",
        "seed",
        "ratios",
        "near_duplicate",
        "normalization",
        "duplicate_rule",
        "output_dir",
        "split_version",
        "ratio_tolerance",
        "class_tolerance",
    }
    if set(value) != required:
        raise ValueError(
            f"split keys mismatch: missing={required - set(value)}, extra={set(value) - required}"
        )
    for key in (
        "dataset_version",
        "dataset_path",
        "id_column",
        "target_column",
        "text_column",
        "audio_column",
        "language_column",
        "output_dir",
        "split_version",
    ):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if (
        value["strategy"] != "stratified_similarity_groups"
        or value["normalization"] != "nfkc_casefold_whitespace_v1"
        or value["duplicate_rule"] != "group_exact_and_near_text"
    ):
        raise ValueError("unsupported splitting strategy or duplicate rule")
    if type(value["seed"]) is not int or value["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    ratios = value["ratios"]
    if (
        set(ratios) != set(NAMES)
        or any(
            type(ratios[n]) not in (int, float) or not 0 < ratios[n] < 1 for n in NAMES
        )
        or abs(sum(ratios.values()) - 1) > 1e-9
    ):
        raise ValueError(
            "ratios must contain positive train, val, test values summing to one"
        )
    near = value["near_duplicate"]
    if (
        set(near) != {"method", "threshold"}
        or near["method"] != "tfidf_char_3_5_cosine"
        or type(near["threshold"]) not in (int, float)
        or not 0 < near["threshold"] <= 1
    ):
        raise ValueError("unsupported near duplicate settings")
    for key in ("ratio_tolerance", "class_tolerance"):
        if type(value[key]) not in (int, float) or not 0 <= value[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    for key in ("dataset_path", "output_dir"):
        p = Path(value[key])
        if p.is_absolute() or p.drive or ".." in p.parts:
            raise ValueError(f"{key} must be a repository-relative path")
    return value


def load_rows(path, cfg):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a nonempty JSON list")
    needed = [
        cfg[k]
        for k in (
            "id_column",
            "target_column",
            "text_column",
            "audio_column",
            "language_column",
        )
    ]
    if len(set(needed)) != len(needed):
        raise ValueError("configured columns must be distinct")
    ids = set()
    audio_paths = set()
    audio_root = path.parent.resolve()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in needed
        ):
            raise ValueError("missing or empty required dataset field")
        sample_id = row[cfg["id_column"]]
        if sample_id in ids:
            raise ValueError("duplicate sample ID")
        ids.add(sample_id)
        audio_value = Path(row[cfg["audio_column"]])
        audio_path = (audio_root / audio_value).resolve()
        if (
            audio_value.is_absolute()
            or audio_value.drive
            or not audio_path.is_relative_to(audio_root)
        ):
            raise ValueError("audio path escapes dataset directory")
        if not audio_path.is_file():
            raise ValueError("missing linked audio file")
        if audio_path in audio_paths:
            raise ValueError("duplicate linked audio file")
        audio_paths.add(audio_path)
    return sorted(rows, key=lambda r: r[cfg["id_column"]])


def normalized(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def groups(rows, cfg):
    texts = [normalized(r[cfg["text_column"]]) for r in rows]
    if any(not t for t in texts):
        raise ValueError("blank normalized transcript")
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(texts)
    similarity = (matrix @ matrix.T).tocoo()
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    threshold = cfg["near_duplicate"]["threshold"]
    for i, j, score in zip(similarity.row, similarity.col, similarity.data):
        if i < j and score + 1e-12 >= threshold:
            parent[root(j)] = root(i)
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[root(i)].append(row)
    return list(result.values()), texts


def assign(grouped, cfg):
    id_key, target = cfg["id_column"], cfg["target_column"]
    labels = sorted({r[target] for group in grouped for r in group})
    if len(labels) != 2:
        raise ValueError("binary target requires exactly two classes")
    if any(len({r[target] for r in group}) != 1 for group in grouped):
        raise ValueError("near duplicate group has conflicting targets")
    totals = Counter(r[target] for group in grouped for r in group)
    allocated = {name: [] for name in NAMES}
    counts = {name: Counter() for name in NAMES}
    for label in labels:
        subset = [g for g in grouped if g[0][target] == label]
        subset.sort(
            key=lambda g: (
                -len(g),
                digest(f"{cfg['seed']}:{min(r[id_key] for r in g)}".encode()),
            )
        )
        for group in subset:
            # Greedy per-class balance; large related components take priority.
            name = min(
                NAMES,
                key=lambda n: (
                    counts[n][label] / cfg["ratios"][n] / totals[label],
                    NAMES.index(n),
                ),
            )
            allocated[name].extend(r[id_key] for r in group)
            counts[name][label] += len(group)
    return {name: sorted(allocated[name]) for name in NAMES}


def read_manifests(directory):
    result = {}
    for name in NAMES:
        with (directory / f"{name}_ids.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["sample_id"]:
                raise ValueError("invalid manifest schema")
            result[name] = [r["sample_id"] for r in reader]
    return result


def validate(rows, grouped, assignments, cfg):
    id_key, target = cfg["id_column"], cfg["target_column"]
    expected = {r[id_key] for r in rows}
    flat = [i for name in NAMES for i in assignments[name]]
    if len(flat) != len(set(flat)) or set(flat) != expected:
        raise ValueError("sample overlap or incomplete accounting")
    owner = {i: name for name in NAMES for i in assignments[name]}
    if any(len({owner[r[id_key]] for r in group}) != 1 for group in grouped):
        raise ValueError("related calls cross split boundaries")
    labels = Counter(r[target] for r in rows)
    distributions = {}
    for name in NAMES:
        subset = [r for r in rows if owner[r[id_key]] == name]
        distributions[name] = dict(sorted(Counter(r[target] for r in subset).items()))
        if abs(len(subset) / len(rows) - cfg["ratios"][name]) > cfg["ratio_tolerance"]:
            raise ValueError(f"{name} size exceeds tolerance")
        for label, total in labels.items():
            if (
                abs(distributions[name].get(label, 0) / total - cfg["ratios"][name])
                > cfg["class_tolerance"]
            ):
                raise ValueError(f"{name} class {label} exceeds tolerance")
    return distributions


def run(cfg_path, mode):
    cfg = config(cfg_path)
    source = ROOT / cfg["dataset_path"]
    output = ROOT / cfg["output_dir"]
    rows = load_rows(source, cfg)
    grouped, texts = groups(rows, cfg)
    if mode == "generate":
        assignments = assign(grouped, cfg)
        distributions = validate(rows, grouped, assignments, cfg)
        output.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            with (output / f"{name}_ids.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["sample_id"])
                writer.writerows([[i] for i in assignments[name]])
    else:
        assignments = read_manifests(output)
        distributions = validate(rows, grouped, assignments, cfg)
        if assignments != assign(grouped, cfg):
            raise ValueError("manifests differ from deterministic assignments")
    checksums = {
        name: digest((output / f"{name}_ids.csv").read_bytes()) for name in NAMES
    }
    metadata = {
        "dataset_version": cfg["dataset_version"],
        "dataset_sha256": digest(source.read_bytes()),
        "split_version": cfg["split_version"],
        "strategy": cfg["strategy"],
        "seed": cfg["seed"],
        "config_sha256": digest(canonical(cfg)),
        "requested_ratios": cfg["ratios"],
        "actual_sizes": {n: len(assignments[n]) for n in NAMES},
        "class_distributions": distributions,
        "group_statistics": {
            "groups": len(grouped),
            "multi_sample_groups": sum(len(g) > 1 for g in grouped),
            "largest_group": max(map(len, grouped)),
        },
        "exclusions": {"count": 0, "reason": "none"},
        "manifest_sha256": checksums,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pyyaml": yaml.__version__,
        },
    }
    if mode == "validate":
        stored = json.loads(
            (output / "split_metadata.json").read_text(encoding="utf-8")
        )
        if stored != metadata:
            raise ValueError(
                "frozen metadata differs from dataset, config, or manifests"
            )
    else:
        (output / "split_metadata.json").write_bytes(canonical(metadata) + b"\n")
    report = {
        "status": "valid",
        "sample_count": len(rows),
        "split_sizes": metadata["actual_sizes"],
        "class_distributions": distributions,
        "groups": metadata["group_statistics"],
        "exact_duplicate_text_groups": sum(n > 1 for n in Counter(texts).values()),
        "conflicting_target_groups": 0,
        "group_overlap": 0,
        "sample_overlap": 0,
        "excluded_samples": 0,
    }
    (output / "split_report.json").write_bytes(canonical(report) + b"\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "validate"))
    parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    args = parser.parse_args()
    print(json.dumps(run(args.params, args.mode), sort_keys=True))


if __name__ == "__main__":
    main()
