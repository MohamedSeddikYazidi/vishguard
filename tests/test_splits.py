import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.data.splits import (
    ROOT,
    assign,
    config,
    groups,
    load_rows,
    read_manifests,
    run,
    validate,
)

CFG = {
    "id_column": "id",
    "target_column": "type",
    "text_column": "script",
    "audio_column": "audio_path",
    "language_column": "language",
    "seed": 42,
    "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
    "near_duplicate": {"method": "tfidf_char_3_5_cosine", "threshold": 0.9},
    "ratio_tolerance": 0.2,
    "class_tolerance": 0.2,
}


class SplitTests(unittest.TestCase):
    def test_versioned_configs_keep_v1_separate(self):
        original = config(ROOT / "configs/splits/v1.yaml")
        current = config(ROOT / "params.yaml")
        self.assertEqual(original["dataset_version"], current["dataset_version"])
        self.assertEqual(original["dataset_path"], current["dataset_path"])
        self.assertEqual(original["seed"], current["seed"])
        self.assertEqual(original["ratios"], current["ratios"])
        self.assertEqual(
            (original["split_version"], original["near_duplicate"]["threshold"]),
            ("v1", 0.9),
        )
        self.assertEqual(
            (current["split_version"], current["near_duplicate"]["threshold"]),
            ("v2", 0.85),
        )
        self.assertNotEqual(original["output_dir"], current["output_dir"])

    def setUp(self):
        self.rows = [
            {
                "id": f"call_{i:02}",
                "type": "fraudulent" if i % 2 else "legitimate",
                "script": f"Unique conversation sample number {i} with enough words for analysis",
                "audio_path": f"audio/{i}.wav",
                "language": "en",
            }
            for i in range(40)
        ]
        self.rows[1]["script"] = self.rows[3]["script"]

    def test_schema_and_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.json"
            (path.parent / "audio").mkdir()
            for i in range(40):
                (path.parent / "audio" / f"{i}.wav").touch()
            path.write_text(json.dumps(self.rows), encoding="utf-8")
            self.assertEqual(len(load_rows(path, CFG)), 40)
            self.rows[1]["id"] = self.rows[0]["id"]
            path.write_text(json.dumps(self.rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate sample ID"):
                load_rows(path, CFG)

    def test_missing_and_duplicate_audio_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.json"
            path.write_text(json.dumps(self.rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing linked audio"):
                load_rows(path, CFG)
            (path.parent / "audio").mkdir()
            for i in range(40):
                (path.parent / "audio" / f"{i}.wav").touch()
            self.rows[1]["audio_path"] = self.rows[0]["audio_path"]
            path.write_text(json.dumps(self.rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate linked audio"):
                load_rows(path, CFG)

    def test_grouping_and_order_invariance(self):
        a, _ = groups(self.rows, CFG)
        b, _ = groups(list(reversed(self.rows)), CFG)
        first = assign(a, CFG)
        second = assign(b, CFG)
        self.assertEqual(first, second)
        self.assertTrue(any({r["id"] for r in g} == {"call_01", "call_03"} for g in a))
        validate(self.rows, a, first, CFG)
        broken = {key: list(value) for key, value in first.items()}
        moved = broken["train"].pop()
        broken["val"].append(moved)
        with self.assertRaises(ValueError):
            validate(
                self.rows,
                a,
                broken,
                {**CFG, "ratio_tolerance": 0, "class_tolerance": 0},
            )

    def test_invalid_configuration(self):
        cfg = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
        cfg["split"]["ratios"]["train"] = 0.8
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "params.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ratios"):
                config(path)

    def test_manifest_loading_and_overlap_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name, ids in {
                "train": ["call_00"],
                "val": ["call_01"],
                "test": ["call_02"],
            }.items():
                with (output / f"{name}_ids.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["sample_id"])
                    writer.writerows([[i] for i in ids])
            self.assertEqual(read_manifests(output)["val"], ["call_01"])
        grouped, _ = groups(self.rows, CFG)
        assignments = assign(grouped, CFG)
        assignments["val"].append(assignments["train"][0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate(self.rows, grouped, assignments, CFG)

    def test_related_pair_cannot_cross_splits(self):
        grouped, _ = groups(self.rows, CFG)
        assignments = assign(grouped, CFG)
        owner = next(name for name, ids in assignments.items() if "call_01" in ids)
        destination = next(name for name in ("train", "val", "test") if name != owner)
        assignments[owner].remove("call_03")
        assignments[destination].append("call_03")
        with self.assertRaisesRegex(ValueError, "related calls"):
            validate(self.rows, grouped, assignments, CFG)

    def test_similarity_chain_is_one_group(self):
        samples = [
            {"id": "a", "type": "fraudulent", "script": "alpha beta gamma delta"},
            {"id": "b", "type": "fraudulent", "script": "alpha beta gamma epsilon"},
            {"id": "c", "type": "fraudulent", "script": "beta gamma epsilon zeta"},
        ]
        trial = {**CFG, "near_duplicate": {**CFG["near_duplicate"], "threshold": 0.5}}
        grouped, _ = groups(samples, trial)
        self.assertEqual(len(grouped), 1)
        with self.assertRaisesRegex(ValueError, "related calls"):
            validate(
                samples, grouped, {"train": ["a", "b"], "val": ["c"], "test": []}, trial
            )

    def test_frozen_fingerprints_reject_stale_data_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data" / "rows.json"
            source.parent.mkdir()
            (source.parent / "audio").mkdir()
            for i in range(40):
                (source.parent / "audio" / f"{i}.wav").touch()
            original = json.dumps(self.rows).encode("utf-8")
            source.write_bytes(original)
            settings = yaml.safe_load(
                (ROOT / "params.yaml").read_text(encoding="utf-8")
            )
            settings["split"].update(
                dataset_path="data/rows.json",
                output_dir="artifacts/splits/v1",
                ratio_tolerance=0.2,
                class_tolerance=0.2,
            )
            params = root / "params.yaml"
            params.write_text(yaml.safe_dump(settings), encoding="utf-8")
            with patch("src.data.splits.ROOT", root):
                run(params, "generate")
                run(params, "validate")
                source.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "frozen metadata differs"):
                    run(params, "validate")
                source.write_bytes(original)
                manifest = root / "artifacts" / "splits" / "v1" / "train_ids.csv"
                manifest.write_bytes(manifest.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "frozen metadata differs"):
                    run(params, "validate")


if __name__ == "__main__":
    unittest.main()
