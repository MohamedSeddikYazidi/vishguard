"""Synthetic-only Phase 4A validation and authorization tests."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np
from mlflow import MlflowClient
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from scipy.special import expit

from src.data.multimodal import frozen_samples
from src.data.splits import ROOT, canonical, config, digest
from src.training.baselines import baseline_specs, evaluate_baseline, metadata_matrix
from src.training.config import SHUFFLE_SEEDS, authorize, load_config, validate
from src.training.diagnostics import _report, compare_diagnostics, dispatch, parser
from src.training.predictions import prediction_payload, save_predictions
from src.training.shuffled_labels import ShuffledTrainingLabels
from src.training.similarity import GROUP_PROTOCOL, prediction_groups, similarity_report


def fixture():
    return {
        part: [
            {
                "id": f"{part}-{i}",
                "partition": part,
                "label": i % 2,
                "language": ("fr", "ar")[i % 2],
                "text": text,
                "audio": "unused.wav",
            }
            for i, text in enumerate(texts)
        ]
        for part, texts in {
            "train": [
                "routine",
                "urgent code now",
                "ordinary",
                "verify your urgent code now",
            ],
            "val": ["routine", "urgent code now"],
        }.items()
    }


class DiagnosticTests(unittest.TestCase):
    def test_training_only_scaler_and_vocabulary(self):
        samples = fixture()
        samples["val"][1]["text"] += " " + " ".join(f"valonly{i}" for i in range(50))
        report, scores, setup = evaluate_baseline(
            samples, {"features": ["word_count"]}, 42
        )
        self.assertEqual(setup["means"], [2.5])
        self.assertEqual(report["metrics"]["accuracy"], 1)
        self.assertEqual(report["support"], {"legitimate": 1, "fraudulent": 1})
        self.assertTrue(np.isfinite(scores["probabilities"]).all())
        lexical = {"tfidf": "word", "estimator": "logistic_regression"}
        _, _, setup = evaluate_baseline(samples, lexical, 42)
        self.assertEqual(setup["vocabulary_size"], 11)

    def test_nearest_neighbor_has_hard_metrics_only_and_deterministic_ties(self):
        samples = fixture()
        samples["val"][0]["text"] = "ZZQQ"
        samples["train"].reverse()
        report, predictions, preprocessing = evaluate_baseline(
            samples,
            {"tfidf": "char", "estimator": "nearest_neighbor"},
            42,
        )
        expected_neighbor = min(
            samples["train"], key=lambda row: digest(row["text"].encode("utf-8"))
        )
        self.assertEqual(
            predictions["neighbors"][0]["nearest_training_call_id"],
            expected_neighbor["id"],
        )
        self.assertIsNone(predictions["probabilities"])
        for key in ("roc_auc", "average_precision", "loss", "brier_score"):
            self.assertIsNone(report["metrics"][key])
            self.assertIn("hard labels only", report["unavailable"][key])
        self.assertEqual(report["nearest_neighbor"]["zero_similarity"], 1)
        self.assertIn("transcript_sha256", preprocessing["tie_policy"])

    def test_metadata_allowlist_and_no_target_or_path_predictors(self):
        samples = fixture()["train"]
        for row in samples:
            row.update(
                duration=999,
                words_count=999,
                emotion="derived",
                filename="fraud.wav",
                speaker_id="fraud",
            )
        values = metadata_matrix(samples, ["word_count", "character_count"])
        self.assertEqual(values[:, 0].tolist(), [1, 3, 1, 5])
        for forbidden in (
            "id",
            "label",
            "language",
            "metadata",
            "audio",
            "filename",
            "speaker_id",
        ):
            with self.assertRaises(ValueError):
                metadata_matrix(samples, [forbidden])
        with patch("src.training.baselines.soundfile.info") as open_header:
            open_header.return_value.duration = 3
            open_header.return_value.samplerate = 16000
            open_header.return_value.channels = 1
            values = metadata_matrix(
                samples, ["duration", "sampling_rate", "channel_count"]
            )
            self.assertEqual(values[0].tolist(), [3, 16000, 1])

    def test_prediction_membership_order_finite_scores_and_local_storage(self):
        samples = fixture()
        groups = prediction_groups(samples)
        examples = [
            (row["id"], row["label"], row["language"]) for row in samples["val"]
        ]
        logits = np.array([-2.0, 1.0])
        results = {
            "examples": examples,
            "labels": np.array([0, 1]),
            "logits": logits,
            "probabilities": expit(logits),
            "predictions": np.array([0, 1]),
        }
        payload = prediction_payload(results, samples["val"], groups)
        self.assertEqual(payload["group_protocol"], GROUP_PROTOCOL)
        self.assertEqual(payload["predictions"][1]["call_id"], "val-1")
        self.assertEqual(
            payload["predictions"][1]["frozen_transcript_group_id"], groups["train-1"]
        )
        for key, corrupted in (
            ("examples", examples[::-1]),
            ("examples", [examples[0], examples[0]]),
            ("labels", [1, 1]),
            ("logits", [float("nan"), 1]),
            ("probabilities", [0.1, 1.1]),
            ("predictions", [1, 0]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                prediction_payload({**results, key: corrupted}, samples["val"], groups)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = save_predictions(root, "synthetic", results, {}, samples=samples)
            self.assertEqual(target, "artifacts/training/private/synthetic.json")
            self.assertEqual(json.loads((root / target).read_bytes()), payload)

    def test_shuffle_preserves_representations_counts_and_validation(self):
        class Dataset:
            cache_fingerprints: ClassVar = {"text": "original"}
            examples = tuple((f"train-{i}", i % 2, "ar") for i in range(12))

            def __len__(self):
                return len(self.examples)

            def __getitem__(self, index):
                return {"label": self.examples[index][1], "text": index}

        original = Dataset()
        validation = copy.deepcopy(fixture()["val"])
        pair = [ShuffledTrainingLabels(original, SHUFFLE_SEEDS[0]) for _ in range(2)]
        self.assertEqual(pair[0].provenance, pair[1].provenance)
        self.assertNotEqual(
            pair[0].provenance,
            ShuffledTrainingLabels(original, SHUFFLE_SEEDS[1]).provenance,
        )
        self.assertEqual(sum(pair[0].labels), 6)
        self.assertTrue(
            any(pair[0][i]["label"] != original[i]["label"] for i in range(12))
        )
        self.assertTrue(
            all(pair[0][i]["text"] == original[i]["text"] for i in range(12))
        )
        self.assertEqual(pair[0].cache_fingerprints, original.cache_fingerprints)
        self.assertEqual(validation, fixture()["val"])
        config = load_config(ROOT / "params.yaml", architecture="concat")
        config["experiment"] = {
            "protocol": "diagnostic_shuffle",
            "shuffle_seed": SHUFFLE_SEEDS[0],
        }
        validate(config)
        config["model"]["variant"] = "gated"
        with self.assertRaises(ValueError):
            validate(config)

    def test_development_join_ignores_held_out_manifest_and_annotation_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = config(ROOT / "params.yaml")
            source = root / split["dataset_path"]
            source.parent.mkdir(parents=True)
            manifest_root = root / split["output_dir"]
            manifest_root.mkdir(parents=True)
            rows = [
                {
                    "id": name,
                    "script": "routine",
                    "type": "legitimate",
                    "language": "fr",
                    "audio_path": f"audio/{name}.wav",
                }
                for name in ("training", "validation")
            ]
            rows.append({"id": "held", "bad": "must not be decoded into a sample"})
            source.write_bytes(canonical(rows))
            hashes = {}
            for part, name in (("train", "training"), ("val", "validation")):
                raw = f"sample_id\n{name}\n".encode()
                (manifest_root / f"{part}_ids.csv").write_bytes(raw)
                hashes[part] = digest(raw)
            (manifest_root / "split_metadata.json").write_bytes(
                canonical(
                    {
                        "dataset_version": split["dataset_version"],
                        "split_version": split["split_version"],
                        "dataset_sha256": digest(source.read_bytes()),
                        "config_sha256": digest(canonical(split)),
                        "actual_sizes": {"train": 1, "val": 1},
                        "manifest_sha256": hashes,
                    }
                )
            )
            selected = frozen_samples(root, split, partitions=("train", "val"))
            self.assertEqual(
                [row["id"] for rows in selected.values() for row in rows],
                ["training", "validation"],
            )
            with self.assertRaisesRegex(ValueError, "only train and val"):
                frozen_samples(root, split, partitions=("test",))
            broken = manifest_root / "val_ids.csv"
            broken.write_bytes(b"sample_id\nvalidation\nvalidation\n")
            with self.assertRaises(ValueError):
                frozen_samples(root, split, partitions=("train", "val"))

    def test_authorization_before_input_access(self):
        with patch.dict(os.environ, {"VISHGUARD_DIAGNOSTIC_EXECUTE": "0"}):
            for arguments in (
                ["baseline", "--execute"],
                ["export", "--run-id", "ignored", "--execute"],
                ["shuffle", "--shuffle-seed", str(SHUFFLE_SEEDS[0]), "--execute"],
            ):
                with self.assertRaisesRegex(ValueError, "DIAGNOSTIC_EXECUTE"):
                    dispatch(parser().parse_args(arguments), Path("nonexistent"))
            with self.assertRaises(ValueError):
                authorize("similarity_log", True)
        with patch.dict(os.environ, {"VISHGUARD_DIAGNOSTIC_EXECUTE": "1"}):
            with self.assertRaises(ValueError):
                authorize("baseline", False)
            authorize("baseline", True)

    def test_similarity_sensitivity_is_descriptive_and_prespecified(self):
        report = similarity_report(fixture())
        self.assertEqual(set(report["thresholds"]), {"0.90", "0.85", "0.80", "0.75"})
        self.assertEqual(report["thresholds"]["0.85"]["crossing_components"], 2)
        self.assertEqual(report["nearest_same_label"], 2)
        self.assertEqual(report["validation_calls"], 2)
        self.assertIn("d06", baseline_specs(ROOT / "configs/diagnostics.yaml"))

    def test_synthetic_mlflow_diagnostic_publishes_only_aggregates(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        uri = "sqlite:///" + (root / "diagnostics.db").as_posix()

        def dispose():
            engine = SqlAlchemyStore._engine_map.pop(uri, None)
            if engine is not None:
                engine.dispose()

        self.addCleanup(dispose)
        data = {
            "dataset_sha256": "synthetic",
            "split_version": "v2",
            "split_files": {"train_ids.csv": "train", "val_ids.csv": "val"},
        }
        spec = {"tfidf": "char", "estimator": "nearest_neighbor"}
        report = _report(
            root,
            {"tracking": {"uri": "sqlite:///diagnostics.db"}},
            "d06",
            42,
            data,
            spec,
            lambda _: evaluate_baseline(fixture(), spec, 42),
        )
        client = MlflowClient(tracking_uri=uri)
        run = client.get_run(report["mlflow_run_id"])
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(
            client.get_experiment(run.info.experiment_id).name, "VishGuard/Diagnostics"
        )
        self.assertEqual(run.data.metrics["val.accuracy"], 1.0)
        self.assertNotIn("val.roc_auc", run.data.metrics)
        paths = {
            item.path for item in client.list_artifacts(run.info.run_id, "reports")
        }
        self.assertEqual(
            paths,
            {
                "reports/summary.json",
                "reports/per_language.json",
                "reports/confusion_matrix.png",
            },
        )
        private = root / "artifacts/training/private" / f"{report['run_id']}.json"
        self.assertIn("nearest_training_call_id", private.read_text(encoding="utf-8"))
        summary = (
            root / "artifacts/training/diagnostics" / report["run_id"] / "summary.json"
        )
        self.assertNotIn(
            "nearest_training_call_id", summary.read_text(encoding="utf-8")
        )
        self.assertEqual(
            next(iter(compare_diagnostics(root).values()))["runs"][0]["type"], "d06"
        )
