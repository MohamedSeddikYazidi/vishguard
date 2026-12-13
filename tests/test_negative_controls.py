"""Synthetic verification of Phase 4C execution and checkpoint boundaries."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from mlflow import MlflowClient
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from torch import nn

from src.data.splits import ROOT
from src.models.multimodal import build_model
from src.training.config import load_config
from src.training.diagnostics import (
    compare_diagnostics,
    dispatch,
    negative_control_summary,
    parser,
)
from src.training.engine import train_one_epoch
from src.training.negative_controls import (
    FIXED_SHUFFLE,
    ZERO_UPDATE,
    run_control,
    weight_fingerprint,
)
from src.training.reproducibility import loader, seed_execution
from src.training.runner import _timed_validation


class SyntheticDataset:
    def __init__(self, partition):
        self.partition = partition
        self.examples = tuple(
            (f"{partition}-{i}", i % 2, ("ar", "en", "fr")[i % 3])
            for i in range(33 if partition == "train" else 6)
        )
        self.cache_fingerprints = {"text": "synthetic-text", "audio": "synthetic-audio"}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        call_id, label, language = self.examples[index]
        return {
            "call_id": call_id,
            "label": label,
            "language": language,
            "text": torch.full((1 + index % 2, 768), (index % 5) / 8),
            "audio": torch.full((1 + index % 2, 1024), (index % 7) / 8),
        }


def sample_rows(partition):
    return [
        {
            "id": identifier,
            "label": label,
            "language": language,
            "partition": partition,
            "text": f"synthetic development phrase {i} type {label}",
        }
        for i, (identifier, label, language) in enumerate(
            SyntheticDataset(partition).examples
        )
    ]


class NegativeControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def test_hash_of_fresh_seeded_weights(self):
        config = load_config(ROOT / "params.yaml", architecture="concat")
        training = config["training"]
        device = torch.device("cpu")
        hashes = []
        for seed in (42, 42, 123):
            seed_execution({**training, "seed": seed}, device)
            model = build_model(config["model"])
            hashes.append(weight_fingerprint(model.state_dict()))
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])
        state = {"weight": torch.tensor([0.5, 1.0])}
        original = weight_fingerprint(state)
        self.assertEqual(
            original, weight_fingerprint({"weight": state["weight"].clone()})
        )
        self.assertNotEqual(
            original, weight_fingerprint({"weight": state["weight"].reshape(2, 1)})
        )
        self.assertNotEqual(original, weight_fingerprint({"other": state["weight"]}))
        self.assertNotEqual(
            original, weight_fingerprint({"weight": state["weight"].double()})
        )

    def test_guard_checks_targets_before_optimizer_update(self):
        dataset = SyntheticDataset("val")
        training = load_config(ROOT / "params.yaml")["training"]
        model = build_model(
            load_config(ROOT / "params.yaml", architecture="concat")["model"]
        )
        optimizer = torch.optim.AdamW(model.parameters())
        criterion = nn.BCEWithLogitsLoss(reduction="none")
        expected = {key: 1 - label for key, label, _ in dataset.examples}
        with (
            patch.object(optimizer, "step", wraps=optimizer.step) as step,
            self.assertRaisesRegex(ValueError, "declared label permutation"),
        ):
            train_one_epoch(
                model,
                loader(dataset, training, shuffle=False),
                criterion,
                optimizer,
                torch.device("cpu"),
                clip=1.0,
                threshold=0.5,
                expected_targets=expected,
            )
        step.assert_not_called()

    def test_authorization_blocks_both_controls_before_dataset_access(self):
        with patch.dict(os.environ, {"VISHGUARD_DIAGNOSTIC_EXECUTE": "0"}):
            for args in (
                ["zero-update", "--seed", "42", "--execute"],
                ["fixed-shuffle", "--shuffle-seed", "101", "--execute"],
            ):
                with (
                    self.subTest(args=args),
                    self.assertRaisesRegex(ValueError, "DIAGNOSTIC_EXECUTE"),
                ):
                    dispatch(parser().parse_args(args), Path("missing-root"))

    def test_seed_aggregation_keeps_missing_distributions_explicit(self):
        rows = {
            42: [
                {
                    "endpoint_policy": {"primary_epoch": 0},
                    "metrics": {"macro_f1": 0.25, "roc_auc": 0.5},
                    "score_distribution": {
                        "probabilities": {
                            "min": 0.49,
                            "max": 0.51,
                            "population_sd": 0.01,
                        }
                    },
                }
            ],
            123: [
                {
                    "endpoint_policy": {"primary_epoch": 0},
                    "metrics": {"macro_f1": 0.75, "roc_auc": 0.6},
                    "score_distribution": None,
                }
            ],
        }
        result = negative_control_summary(ZERO_UPDATE, "synthetic-protocol", rows)
        metrics = result["primary_metrics"]
        self.assertEqual(metrics["macro_f1"]["mean"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"]["sample_sd"], 0.3535533905932738)
        self.assertEqual(metrics["roc_auc"]["n"], 2)
        self.assertEqual(
            result["primary_score_dispersion"]["probabilities"]["population_sd"]["n"], 1
        )
        self.assertIsNone(result["primary_score_dispersion"]["logits"]["max"]["mean"])
        rows[42].append(rows[42][0])
        self.assertEqual(
            negative_control_summary(ZERO_UPDATE, "synthetic-protocol", rows)[
                "duplicate_seeds"
            ],
            [42],
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for training_seed, shuffle_seed in ((42, 101), (123, 211)):
            name = f"synthetic-{training_seed}"
            path = root / "artifacts/training/completed" / name
            path.mkdir(parents=True)
            (path / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "FINISHED",
                        "run_id": name,
                        "seed": training_seed,
                        "diagnostic_type": "shuffled_training_labels",
                        "protocol_sha256": "same-structural-protocol",
                        "label_permutation": {"shuffle_seed": shuffle_seed},
                        "data": {
                            "dataset_sha256": "synthetic",
                            "split_version": "v2",
                            "split_files": {},
                        },
                        "validation": {"support": {}, "metrics": {"macro_f1": 0.5}},
                    }
                ),
                encoding="utf-8",
            )
        groups = next(iter(compare_diagnostics(root).values()))["negative_controls"]
        self.assertEqual({group["fixed_training_seed"] for group in groups}, {42, 123})
        self.assertTrue(
            all(group["primary_metrics"]["macro_f1"]["n"] == 1 for group in groups)
        )

    def test_synthetic_fixed_control_order_private_outputs_and_protocol_separation(
        self,
    ):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(ROOT / "params.yaml", directory / "params.yaml")
        config = yaml.safe_load((directory / "params.yaml").read_bytes())
        config["training"]["device"] = "cpu"
        (directory / "params.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        uri = "sqlite:///" + (directory / "controls.db").as_posix()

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
        events = []

        def dataset(partition, *, root):
            self.assertEqual(root, directory)
            self.assertIn(partition, ("train", "val"))
            events.append(f"load_{partition}")
            return SyntheticDataset(partition)

        def frozen_samples(_root, _split, *, partitions):
            self.assertFalse(set(partitions) - {"train", "val"})
            events.append("metadata_" + "_".join(partitions))
            return {partition: sample_rows(partition) for partition in partitions}

        def validate_model(*args, **kwargs):
            self.assertFalse(args[0].training)
            events.append("validation")
            result = _timed_validation(*args, **kwargs)
            self.assertFalse(args[0].training)
            return result

        adam = torch.optim.AdamW

        def optimizer(*args, **kwargs):
            events.append("optimizer_start")
            instance = adam(*args, **kwargs)
            original_step = instance.step

            def tracked_step(*args, **kwargs):
                events.append("optimizer_step")
                return original_step(*args, **kwargs)

            instance.step = tracked_step
            return instance

        prefix = "src.training.negative_controls."
        with (
            patch.dict(os.environ, {"VISHGUARD_DIAGNOSTIC_EXECUTE": "1"}),
            patch(prefix + "CachedFeatureDataset", side_effect=dataset),
            patch(prefix + "frozen_samples", side_effect=frozen_samples),
            patch(
                prefix + "metadata_matrix",
                side_effect=lambda rows, _: np.array(
                    [(i % 7, i % 5) for i in range(len(rows))]
                ),
            ),
            patch(prefix + "source_fingerprints", return_value={"synthetic": "source"}),
            patch(prefix + "git", return_value="synthetic"),
            patch(prefix + "_timed_validation", side_effect=validate_model),
            patch(prefix + "torch.optim.AdamW", side_effect=optimizer),
        ):
            with patch(
                prefix + "load_file",
                side_effect=AssertionError("zero control must not load weights"),
            ):
                zero = run_control(
                    directory,
                    ZERO_UPDATE,
                    seed=42,
                    shuffle_seed=None,
                    execute_flag=True,
                    split={},
                    data=data,
                    uri=uri,
                )
            self.assertEqual(zero["optimizer_steps"], 0)
            self.assertEqual(
                zero["initial_weights_sha256"], zero["endpoints"]["0"]["weights_sha256"]
            )
            self.assertEqual(events, ["load_val", "metadata_train_val", "validation"])
            events.clear()
            fixed = run_control(
                directory,
                FIXED_SHUFFLE,
                seed=42,
                shuffle_seed=101,
                execute_flag=True,
                split={},
                data=data,
                uri=uri,
            )

        first_val = events.index("load_val")
        self.assertEqual(events[:first_val].count("optimizer_step"), 30)
        self.assertEqual(
            events[first_val:],
            [
                "load_val",
                "metadata_train_val",
                "validation",
                "validation",
                "validation",
            ],
        )
        self.assertEqual(
            fixed["initial_weights_sha256"], zero["initial_weights_sha256"]
        )
        self.assertEqual(fixed["completed_epochs"], 15)
        self.assertEqual(fixed["optimizer_steps"], 30)
        self.assertEqual(set(fixed["endpoints"]), {"1", "3", "15"})
        self.assertEqual(fixed["validation"], fixed["endpoints"]["15"]["validation"])
        self.assertEqual(
            fixed["label_permutation"]["original_support"],
            fixed["label_permutation"]["shuffled_support"],
        )
        self.assertNotIn("best_epoch", fixed)
        base = directory / "artifacts/training"
        history = json.loads(
            (
                base / "diagnostics" / fixed["run_id"] / "reports/training_history.json"
            ).read_bytes()
        )
        self.assertEqual([row["epoch"] for row in history], list(range(1, 16)))
        self.assertTrue(
            all(row["target_verification"]["verified_targets"] == 33 for row in history)
        )
        self.assertTrue(
            all(row["target_verification"]["verified_batches"] == 2 for row in history)
        )
        self.assertEqual(
            len(
                {
                    row["target_verification"]["ordered_batches_sha256"]
                    for row in history
                }
            ),
            15,
        )
        for report, epochs in ((zero, (0,)), (fixed, (1, 3, 15))):
            for epoch in epochs:
                path = base / "private" / f"{report['run_id']}-epoch-{epoch}.json"
                payload = json.loads(path.read_bytes())
                self.assertEqual(
                    [row["call_id"] for row in payload["predictions"]],
                    [row[0] for row in SyntheticDataset("val").examples],
                )
                self.assertEqual(
                    [row["true_label"] for row in payload["predictions"]],
                    [0, 1, 0, 1, 0, 1],
                )
                self.assertTrue(
                    all(
                        row["frozen_transcript_group_id"]
                        for row in payload["predictions"]
                    )
                )
        comparison = next(iter(compare_diagnostics(directory).values()))
        self.assertEqual(
            {row["type"] for row in comparison["negative_controls"]},
            {ZERO_UPDATE, FIXED_SHUFFLE},
        )
        client = MlflowClient(tracking_uri=uri)
        for report in (zero, fixed):
            logged = client.get_run(report["mlflow_run_id"])
            self.assertEqual(logged.info.status, "FINISHED")
            self.assertEqual(
                client.get_experiment(logged.info.experiment_id).name,
                "VishGuard/Diagnostics",
            )
            self.assertEqual(logged.data.params["protocol"], report["diagnostic_type"])
            self.assertEqual(
                logged.data.metrics["total_optimizer_steps"], report["optimizer_steps"]
            )
            artifacts = {
                item.path
                for item in client.list_artifacts(logged.info.run_id, "reports")
            }
            self.assertFalse(
                any(
                    "private" in path or "predictions" in path or "safetensors" in path
                    for path in artifacts
                )
            )
