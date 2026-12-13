"""Synthetic-only training verification and isolated MLflow lifecycle checks."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlflow
import numpy as np
import torch
import yaml
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

from src.data.splits import ROOT
from src.models.multimodal import VARIANTS, build_model
from src.training.checkpoint import read_latest, selection
from src.training.cli import parser
from src.training.config import authorize, load_config, required_modalities, validate
from src.training.engine import diagnostics, train_one_epoch, validate_epoch
from src.training.metrics import binary_metrics
from src.training.reporting import compare
from src.training.reproducibility import (
    device_for,
    loader,
    restore_rng,
    rng_state,
    seed_execution,
)
from src.training.runner import OUTPUT, execute


class SyntheticCalls:
    def __init__(self, modalities, prefix):
        self.modalities = modalities
        self.examples = tuple(
            (f"{prefix}-{i}", i % 2, ("ar", "en", "fr")[i % 3]) for i in range(7)
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        identifier, label, language = self.examples[index]
        features = {
            name: torch.full((1 + index % 3, width), (index - 3) / 10)
            for name, width in (("text", 768), ("audio", 1024))
            if name in self.modalities
        }
        return {"call_id": identifier, "label": label, "language": language, **features}


def synthetic_config(variant="gated"):
    config = load_config(ROOT / "params.yaml", architecture=variant)
    config["training"].update(
        device="cpu", batch_size=3, max_epochs=3, scheduler="cosine"
    )
    config["model"].update(
        projection_dim=8, attention_heads=2, attention_ff_dim=12, hidden_dims=[8, 4]
    )
    return config


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, original_threads)

    def setUp(self):
        self.config = synthetic_config()
        self.device = device_for(self.config["training"])
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )

    def test_reject_invalid_protocol_settings_and_unauthorized_execution(self):
        for block, key, value in (
            ("model", "variant", "unknown"),
            ("training", "device", "tpu"),
            ("training", "batch_size", 0),
            ("training", "batch_size", True),
            ("training", "precision", "fp16"),
            ("training", "learning_rate", float("nan")),
            ("training", "train_partition", "test"),
            ("evaluation", "partition", "test"),
            ("evaluation", "shuffle", True),
            ("evaluation", "threshold", 0.25),
        ):
            with self.subTest(key=key):
                config = copy.deepcopy(self.config)
                config[block][key] = value
                with self.assertRaises(ValueError):
                    validate(config)
        with patch.dict(os.environ, {"VISHGUARD_TRAIN_EXECUTE": "0"}):
            for command in ("train", "resume", "validate"):
                with self.assertRaisesRegex(ValueError, "VISHGUARD_TRAIN_EXECUTE"):
                    authorize(command, True)
        with patch.dict(os.environ, {"VISHGUARD_TRAIN_EXECUTE": "1"}):
            with self.assertRaises(ValueError):
                authorize("train", False)
            authorize("train", True)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parser().parse_args(["train", "--partition", "test"])
        with patch("torch.cuda.is_available", return_value=False):
            cuda = {**self.config["training"], "device": "cuda", "deterministic": False}
            with self.assertRaisesRegex(RuntimeError, "CUDA device is unavailable"):
                device_for(cuda)

    def test_seeding_loader_and_boundary_rng(self):
        training = self.config["training"]
        data = SyntheticCalls(("text",), "calls")
        seed_execution(training, self.device)
        loaders = {"train": loader(data, training, shuffle=True)}
        state = rng_state(self.device, loaders)

        def draw():
            import random

            return (
                random.random(),
                np.random.rand(),
                torch.rand(1).item(),
                [batch["call_ids"] for batch in loaders["train"]],
            )

        expected = draw()
        restore_rng(state, self.device, loaders)
        self.assertEqual(expected, draw())
        seed_execution(training, self.device)
        loaders["train"] = loader(
            SyntheticCalls(("audio",), "calls"), training, shuffle=True
        )
        self.assertEqual(expected, draw())

    def test_metrics_global_aggregation_threshold_class_and_undefined_values(self):
        result = binary_metrics([1, 0, 1], [0.5, 0.9, 0.1], [1, 2, 9], 0.5)
        self.assertEqual(
            result["confusion_matrix"], {"tp": 1, "fp": 1, "fn": 1, "tn": 0}
        )
        self.assertEqual(result["metrics"]["loss"], 4)
        self.assertAlmostEqual(result["metrics"]["macro_f1"], 0.25)
        self.assertAlmostEqual(result["metrics"]["fraud_precision"], 0.5)
        self.assertAlmostEqual(result["metrics"]["fraud_recall"], 0.5)
        missing = binary_metrics([0, 0], [0.1, 0.2], [1, 2], 0.5)
        for key in (
            "fraud_precision",
            "fraud_recall",
            "fraud_f1",
            "macro_f1",
            "roc_auc",
            "average_precision",
        ):
            self.assertIsNone(missing["metrics"][key])
            self.assertTrue(missing["unavailable"][key])
        empty = binary_metrics([], [], [], 0.5)
        self.assertEqual(empty["samples"], 0)
        self.assertIsNone(empty["metrics"]["loss"])

    def test_shared_training_all_variants_and_ordered_validation(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                config = synthetic_config(variant)
                training = config["training"]
                seed_execution(training, self.device)
                model = build_model(config["model"])
                dataset = SyntheticCalls(required_modalities(variant), "calls")
                batches = loader(dataset, training, shuffle=True)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                before = copy.deepcopy(model.state_dict())
                stats = train_one_epoch(
                    model,
                    batches,
                    self.criterion,
                    optimizer,
                    self.device,
                    clip=0.01,
                    threshold=0.5,
                )
                self.assertEqual(stats["optimizer_steps"], 3)
                self.assertEqual(stats["samples"], 7)
                self.assertGreater(stats["clipping_frequency"], 0)
                self.assertTrue(
                    any(
                        not torch.equal(before[key], value)
                        for key, value in model.state_dict().items()
                    )
                )
                after_training = copy.deepcopy(model.state_dict())
                optimizer_state = copy.deepcopy(optimizer.state_dict())
                ordered = loader(dataset, training, shuffle=False)
                with diagnostics(model, 1) as diagnostic:
                    validation, samples = validate_epoch(
                        model, ordered, self.criterion, self.device, threshold=0.5
                    )
                self.assertEqual(tuple(samples["examples"]), dataset.examples)
                self.assertEqual(validation["languages"]["Arabic"]["samples"], 3)
                self.assertEqual(
                    validation["languages"]["English"]["support"]["fraudulent"], 1
                )
                self.assertEqual(
                    validation["languages"]["French"]["support"]["fraudulent"], 1
                )
                targets = torch.tensor(samples["labels"], dtype=torch.float64)
                probabilities = torch.tensor(
                    samples["probabilities"], dtype=torch.float64
                )
                expected = torch.nn.functional.binary_cross_entropy(
                    probabilities, targets
                )
                self.assertAlmostEqual(
                    validation["metrics"]["loss"], expected.item(), places=6
                )
                torch.testing.assert_close(
                    after_training, model.state_dict(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    optimizer_state, optimizer.state_dict(), rtol=0, atol=0
                )
                if variant == "gated":
                    self.assertIn("gate", diagnostic)
                if variant == "cross_attention":
                    self.assertEqual(diagnostic["text_query_attention"]["batches"], 1)
                with self.assertRaisesRegex(ValueError, "frozen manifest order"):
                    validate_epoch(
                        model, batches, self.criterion, self.device, threshold=0.5
                    )

    def test_invalid_numeric_state_raises_before_update(self):
        self.config["model"]["variant"] = "text_only"
        model = build_model(self.config["model"])
        with torch.no_grad():
            model.classifier[-1].bias.fill_(float("nan"))
        optimizer = torch.optim.AdamW(model.parameters())
        batches = loader(
            SyntheticCalls(("text",), "synthetic"),
            self.config["training"],
            shuffle=True,
        )
        with self.assertRaisesRegex(ValueError, "nonfinite logits"):
            train_one_epoch(
                model,
                batches,
                self.criterion,
                optimizer,
                self.device,
                clip=1,
                threshold=0.5,
            )
        self.assertFalse(optimizer.state)

    def test_cuda_deterministic_optimizer_updates_all_variants(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        if torch.cuda.is_initialized() and os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (
            ":4096:8",
            ":16:8",
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "tests",
                    "-p",
                    "test_training.py",
                    "-k",
                    "cuda_deterministic",
                    "-q",
                ],
                cwd=ROOT,
                env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                check=True,
                timeout=90,
            )
            return
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                config = synthetic_config(variant)
                training = {**config["training"], "device": "cuda"}
                device = device_for(training)
                seed_execution(training, device)
                model = build_model(config["model"]).to(device)
                batches = loader(
                    SyntheticCalls(required_modalities(variant), "cuda"),
                    training,
                    shuffle=True,
                )
                optimizer = torch.optim.AdamW(model.parameters())
                result = train_one_epoch(
                    model,
                    batches,
                    self.criterion,
                    optimizer,
                    device,
                    clip=1,
                    threshold=0.5,
                )
                self.assertEqual(result["optimizer_steps"], 3)
                self.assertTrue(np.isfinite(result["metrics"]["loss"]))

    def test_selection_with_loss_tie_break_and_patience_counter(self):
        best, improved = selection(None, 1, {"macro_f1": 0.5, "loss": 0.8}, 1e-8)
        self.assertTrue(improved)
        best, improved = selection(best, 2, {"macro_f1": 0.5 + 1e-9, "loss": 0.7}, 1e-8)
        self.assertTrue(improved)
        best, improved = selection(best, 3, {"macro_f1": 0.5, "loss": 0.7}, 1e-8)
        self.assertFalse(improved)
        self.assertEqual((best["epoch"], best["counter"]), (2, 1))
        best, improved = selection(best, 4, {"macro_f1": 0.51, "loss": 0.9}, 1e-8)
        self.assertTrue(improved)
        self.assertEqual((best["epoch"], best["counter"]), (4, 0))

    def test_isolated_mlflow_failure_and_exact_epoch_boundary_resume(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        uri = "sqlite:///" + (root / "tracking.db").as_posix()

        def close_sqlite():
            engine = SqlAlchemyStore._engine_map.pop(uri, None)
            if engine is not None:
                engine.dispose()

        self.addCleanup(close_sqlite)
        data = {
            "dataset_version": "v1",
            "dataset_sha256": "synthetic",
            "split_version": "v2",
            "split_files": {"train_ids.csv": "synthetic"},
            "cache_version": "v1",
            "caches": {"train": {"text": "synthetic"}, "val": {"text": "synthetic"}},
            "encoder_revisions": {"text": "synthetic"},
        }
        provenance = {
            "data": data,
            "environment": {"python": "synthetic", "versions": {}, "hardware": {}},
            "determinism": {},
            "git_commit": "synthetic",
        }
        identity = {
            **dict.fromkeys(
                (
                    "config_sha256",
                    "model_sha256",
                    "training_sha256",
                    "implementation_sha256",
                ),
                "synthetic",
            ),
            "architecture": "gated",
            "data": data,
        }
        self.enterContext(
            patch.dict(
                os.environ,
                {"VISHGUARD_TRAIN_EXECUTE": "1", "IGNORED_SECRET": "fake-secret"},
            )
        )
        self.enterContext(
            patch(
                "src.training.runner.settings",
                return_value=({"tracking": {"uri": "sqlite:///tracking.db"}}, {}),
            )
        )
        self.enterContext(
            patch(
                "src.training.runner.execution_provenance",
                return_value=(provenance, identity, "synthetic"),
            )
        )
        self.enterContext(
            patch(
                "src.training.runner.datasets_for",
                side_effect=lambda *_: {
                    key: SyntheticCalls(("text", "audio"), key)
                    for key in ("train", "val")
                },
            )
        )
        full = execute(root, self.config, command="train", execute_flag=True)
        self.enterContext(
            patch.dict(os.environ, {"MLFLOW_RUN_ID": full["mlflow_run_id"]})
        )
        work = root / OUTPUT / "work"
        with (
            patch("src.training.runner.log_epoch", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            execute(root, self.config, command="train", execute_flag=True)
        interrupted = next(
            path for path in work.iterdir() if path.name != full["run_id"]
        )
        checkpoint = read_latest(interrupted, identity)
        self.assertEqual(checkpoint["epoch"], 1)
        with self.assertRaisesRegex(ValueError, "incompatible checkpoint"):
            read_latest(interrupted, {**identity, "architecture": "changed"})
        with self.assertRaisesRegex(ValueError, "incompatible checkpoint"):
            read_latest(
                interrupted, {**identity, "data": {"cache_version": "different"}}
            )
        resumed = execute(
            root,
            self.config,
            command="resume",
            execute_flag=True,
            run_id=interrupted.name,
        )
        self.assertEqual(
            full["validation"]["metrics"], resumed["validation"]["metrics"]
        )
        self.assertEqual(full["best_epoch"], resumed["best_epoch"])
        self.assertEqual(full["optimizer_steps"], resumed["optimizer_steps"])
        original = read_latest(work / full["run_id"], identity)
        recovery = read_latest(interrupted, identity)
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(original[key], recovery[key], rtol=0, atol=0)
        self.assertEqual(original["best"], recovery["best"])
        for key in ("numpy", "python", "cuda"):
            self.assertEqual(original["rng"][key], recovery["rng"][key])
        for key in ("torch", "loaders"):
            torch.testing.assert_close(
                original["rng"][key], recovery["rng"][key], rtol=0, atol=0
            )
        self.assertTrue((interrupted / "best-1.safetensors").exists())

        client = mlflow.MlflowClient(tracking_uri=uri)
        self.assertEqual(client.get_run(full["mlflow_run_id"]).info.status, "FINISHED")
        failed_id = checkpoint["mlflow_run_id"]
        self.assertEqual(client.get_run(failed_id).info.status, "KILLED")
        logged = client.get_run(resumed["mlflow_run_id"])
        self.assertEqual(logged.info.status, "FINISHED")
        self.assertEqual(logged.data.tags["continuation_of_run_id"], failed_id)
        self.assertEqual(logged.data.params["training.seed"], "42")
        self.assertNotIn("fake-secret", str(logged.data))
        steps = [
            entry.step
            for entry in client.get_metric_history(logged.info.run_id, "val.macro_f1")
        ]
        self.assertEqual(steps, [2, 3])
        artifacts = {
            artifact.path
            for artifact in client.list_artifacts(logged.info.run_id, "reports")
        }
        self.assertIn("reports/calibration.png", artifacts)
        self.assertIn("reports/diagnostics.json", artifacts)
        for path in artifacts:
            self.assertFalse(path.endswith((".safetensors", ".pt")))
        self.assertFalse((root / OUTPUT / "private").exists())
        validation = execute(
            root,
            self.config,
            command="validate",
            execute_flag=True,
            run_id=interrupted.name,
        )
        self.assertEqual(
            validation["validation"]["metrics"], resumed["validation"]["metrics"]
        )
        with (
            patch(
                "src.training.runner.log_epoch", side_effect=RuntimeError("fake-secret")
            ),
            self.assertRaises(RuntimeError),
        ):
            execute(root, self.config, command="train", execute_flag=True)
        experiment = client.get_experiment_by_name("VishGuard/PilotExperiments")
        failed = [
            run
            for run in client.search_runs([experiment.experiment_id])
            if run.info.status == "FAILED"
        ]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].data.tags["failure_type"], "RuntimeError")
        self.assertNotIn("fake-secret", str(failed[0].data))

    def test_comparison_pairs_seeds_and_rejects_incompatible_inputs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = []
        for variant in ("concat", "gated"):
            for seed in (42, 123):
                path = root / f"{variant}-{seed}"
                path.mkdir()
                summary = {
                    "status": "FINISHED",
                    "protocol_sha256": "shared",
                    "run_id": path.name,
                    "architecture": variant,
                    "seed": seed,
                    "best_epoch": 1,
                    "training_seconds": 2,
                    "peak_allocated_bytes": None,
                    "peak_reserved_bytes": None,
                    "parameters": 100,
                    "config_sha256": "synthetic",
                    "cache_fingerprints": {"val": {"text": "cache"}},
                    "validation": {
                        "metrics": dict.fromkeys(
                            (
                                "macro_f1",
                                "fraud_precision",
                                "fraud_recall",
                                "roc_auc",
                                "average_precision",
                            ),
                            0.5,
                        )
                    },
                }
                (path / "summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                paths.append(path)
        report = compare(paths)["shared"]
        self.assertEqual(report["paired"][0]["shared_seeds"], [42, 123])
        self.assertEqual(
            report["by_architecture"]["concat"]["macro_f1"]["sample_std"], 0
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare([*paths, paths[0]])
        summary["cache_fingerprints"]["val"]["text"] = "different"
        (paths[-1] / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "feature-cache"):
            compare(paths)
        summary["protocol_sha256"] = "separate"
        (paths[-1] / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "protocol"):
            compare(paths)
        self.assertEqual(
            set(compare(paths, separate_protocols=True)), {"shared", "separate"}
        )

    def test_dvc_default_pipeline_has_no_training_or_extraction_stage(self):
        default = yaml.safe_load((ROOT / "dvc.yaml").read_bytes())
        features = yaml.safe_load((ROOT / "configs/features/dvc.yaml").read_bytes())
        self.assertTrue(
            all(
                "src.data.splits" in stage["cmd"]
                for stage in default["stages"].values()
            )
        )
        self.assertTrue(
            all(
                "--partition ${item.partition}" in stage["do"]["cmd"]
                for stage in features["stages"].values()
            )
        )
        self.assertNotIn("training", str(default))
        self.assertNotIn("training", str(features))
        self.assertIn(
            "/artifacts/training/work/",
            (ROOT / ".gitignore").read_text(encoding="utf-8"),
        )
