import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from src.data.multimodal import calls
from src.data.splits import ROOT, canonical, digest
from src.features.cli import authorize
from src.features.encoders import audio_sequence, text_sequence, waveform
from src.features.extract import run_extraction, shard_specs, validate_cache
from src.features.operations import Timings, disk_preflight
from src.features.settings import directories, settings
from src.tracking.local import filtered


class FeatureTests(unittest.TestCase):
    def test_timing_synchronizes_and_preflight_blocks_low_space(self):
        markers = []
        timing = Timings()
        with timing.measure("inference", lambda: markers.append("sync")):
            markers.append("forward")
        self.assertEqual(markers, ["sync", "forward", "sync"])
        self.assertGreater(timing.seconds["inference"], 0)
        policy = {"reserve_mib": 1, "margin_percent": 15}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch(
                "src.features.operations.disk_usage",
                return_value=SimpleNamespace(free=1),
            ):
                with self.assertRaisesRegex(ValueError, "insufficient disk"):
                    disk_preflight(folder, 100, 768, 128, 32, policy, dvc_cache=folder)
                estimate = disk_preflight(
                    folder, 100, 768, 128, 32, policy, dvc_cache=folder, enforce=False
                )
                self.assertFalse(estimate["sufficient"])
                self.assertGreater(
                    estimate["output_required_bytes"],
                    2 * estimate["maximum_tensor_bytes"],
                )

    def test_frozen_join_rejects_changed_manifest_and_mismatched_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = yaml.safe_load(
                (ROOT / "params.yaml").read_text(encoding="utf-8")
            )
            split = original["split"]
            split.update(dataset_path="data/calls.json", output_dir="split")
            params = root / "params.yaml"
            params.write_text(yaml.safe_dump(original), encoding="utf-8")
            raw = root / "data"
            (raw / "audio").mkdir(parents=True)
            (raw / "transcripts").mkdir()
            frozen = root / "split"
            frozen.mkdir()
            memberships = {"train": "z", "val": "a", "test": "m"}
            checksums = {}
            rows = []
            for partition, key in memberships.items():
                text = f"Fixture {key}"
                (raw / "audio" / f"{key}.wav").touch()
                (raw / "transcripts" / f"{key}.txt").write_text(text, encoding="utf-8")
                rows.append(
                    {
                        "id": key,
                        "type": "legitimate",
                        "language": "en",
                        "script": text,
                        "audio_path": f"audio/{key}.wav",
                    }
                )
                csv = f"sample_id\n{key}\n".encode()
                (frozen / f"{partition}_ids.csv").write_bytes(csv)
                checksums[partition] = digest(csv)
            source = canonical(list(reversed(rows)))
            (raw / "calls.json").write_bytes(source)
            (frozen / "split_metadata.json").write_bytes(
                canonical(
                    {
                        "dataset_version": "v1",
                        "split_version": "v2",
                        "dataset_sha256": digest(source),
                        "config_sha256": digest(canonical(split)),
                        "actual_sizes": dict.fromkeys(memberships, 1),
                        "manifest_sha256": checksums,
                    }
                )
            )
            self.assertEqual(calls(root, params)["train"][0]["text"], "Fixture z")
            file = raw / "transcripts/z.txt"
            file.write_text("Mismatch", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "transcript file differs"):
                calls(root, params)
            file.write_text("Fixture z", encoding="utf-8")
            (frozen / "train_ids.csv").write_bytes(b"sample_id\r\nz\r\n")
            with self.assertRaisesRegex(ValueError, "modified frozen manifest"):
                calls(root, params)

    def test_configuration_and_execution_guards(self):
        cfg, _ = settings(ROOT / "params.yaml")
        self.assertEqual(cfg["extraction"]["text_batch_size"], 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "params.yaml"
            value = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
            value["multimodal"]["text"]["revision"] = "main"
            path.write_text(yaml.safe_dump(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                settings(path)
        args = SimpleNamespace(
            command="extract",
            smoke=False,
            partition="test",
            execute=True,
            authorize_test=False,
            authorize_smoke=False,
        )
        with patch.dict(os.environ, {"VISHGUARD_FEATURE_EXECUTE": "1"}):
            with self.assertRaises(ValueError):
                authorize(args, cfg["extraction"])
            args.authorize_test = True
            authorize(args, cfg["extraction"])
            args.execute = False
            with self.assertRaises(ValueError):
                authorize(args, cfg["extraction"])
        args.smoke = True
        args.authorize_smoke = True
        with self.assertRaises(ValueError):
            authorize(args, cfg["extraction"])
        args.partition = "train"
        authorize(args, cfg["extraction"])
        self.assertNotEqual(
            directories(ROOT, cfg, "text", "train", True),
            directories(ROOT, cfg, "text", "train", False),
        )

    def test_mocked_encoder_windows(self):
        import torch

        class Mock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.config = SimpleNamespace(
                    hidden_size=1, conv_kernel=[2], conv_stride=[2]
                )

            def forward(self, input_ids=None, input_values=None, attention_mask=None):
                assert (
                    not self.training
                    and not self.weight.requires_grad
                    and torch.is_inference_mode_enabled()
                )
                if input_ids is not None:
                    assert input_ids.shape == attention_mask.shape
                    values = input_ids
                else:
                    values = input_values[:, 1::2]
                return SimpleNamespace(last_hidden_state=values.unsqueeze(-1))

        class Tokenizer:
            pad_token_id = 99

            def __call__(self, _text, **_opts):
                return {"input_ids": list(range(9))}

            def num_special_tokens_to_add(self, **_opts):
                return 2

            def build_inputs_with_special_tokens(self, ids):
                return [100, *ids, 101]

        result = text_sequence("fixture", Tokenizer(), Mock(), "cpu", size=6, overlap=2)
        np.testing.assert_array_equal(result[:, 0], np.arange(9))

        def processor(values, **kwargs):
            self.assertFalse(kwargs["padding"])
            return {"input_values": torch.tensor(values).unsqueeze(0)}

        result = audio_sequence(
            np.arange(13), processor, Mock(), "cpu", rate=2, seconds=3, overlap=1
        )
        np.testing.assert_array_equal(result[:, 0], np.arange(1, 13, 2))
        with self.assertRaises(ValueError):
            audio_sequence(np.arange(1), processor, Mock(), "cpu")

    def test_stereo_downmix_and_resample(self):
        import soundfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.wav"
            channel = np.full(240, 0.25, dtype=np.float32)
            soundfile.write(path, np.stack((channel, -channel), axis=1), 24000)
            actual = waveform(path)
            np.testing.assert_array_equal(actual, np.zeros(160))

    def test_interrupted_resume_and_integrity_with_sqlite(self):
        from mlflow import MlflowClient
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            root = Path(directory)
            uri = f"sqlite:///{(root / 'tracking.db').as_posix()}"
            cleanup.callback(lambda: SqlAlchemyStore._engine_map[uri].dispose())
            tracking = {"uri": uri, "experiment": "synthetic"}
            origin = {
                "modality": "text",
                "partition": "train",
                "smoke": True,
                "dataset_sha256": "fixture",
                "split_version": "v2",
                "manifest_sha256": {},
                "lock_sha256": "fixture",
                "python": "fixture",
                "software": {},
                "encoder": {"hidden_dimension": 2},
                "extraction": {"shard_size": 1, "maximum_positions": 128},
            }
            samples = [{"id": str(n), "text": "private fixture"} for n in range(2)]
            specs = list(shard_specs(samples, origin))
            stage, final = root / "partial", root / "final"
            visited = []

            def factory(_modality, _encoder, _extract, timing):
                def encode(sample):
                    visited.append(sample["id"])
                    if visited == ["0", "1"]:
                        raise KeyboardInterrupt
                    with timing.measure("inference"):
                        return np.ones((4, 2)), 1

                return encode

            with self.assertRaises(KeyboardInterrupt):
                run_extraction(ROOT, final, stage, specs, origin, tracking, factory)
            self.assertFalse(final.exists())
            self.assertTrue((stage / "00000.json").exists())
            index = run_extraction(ROOT, final, stage, specs, origin, tracking, factory)
            self.assertEqual(visited, ["0", "1", "1"])
            self.assertEqual(validate_cache(final, specs, origin), index)
            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment_by_name("synthetic")
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual({run.info.status for run in runs}, {"FINISHED", "KILLED"})
            finished = next(run for run in runs if run.info.status == "FINISHED")
            self.assertEqual(finished.data.metrics["reused_shards"], 1)
            self.assertEqual(finished.data.metrics["new_chunks"], 1)
            self.assertGreater(finished.data.metrics["inference_chunks_per_second"], 0)
            for phase in (
                "model_loading",
                "preprocessing",
                "inference",
                "compression",
                "serialization",
                "cache_validation",
                "total_execution",
            ):
                self.assertIn(f"{phase}_seconds", finished.data.metrics)
            self.assertIn(
                "validation.json",
                {item.path for item in client.list_artifacts(finished.info.run_id)},
            )
            self.assertNotIn("private fixture", json.dumps(finished.data.params))
            self.assertEqual(
                filtered({"safe": 1, "secret": "private fixture"}, {"safe"}),
                {"safe": 1},
            )
            changed = list(
                shard_specs([dict(samples[0], text="changed"), samples[1]], origin)
            )
            with self.assertRaises(ValueError):
                validate_cache(final, changed, origin)
            (final / "00000.safetensors").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                validate_cache(final, specs, origin)

            def broken(*_args):
                raise ValueError("private fixture")

            with self.assertRaisesRegex(
                RuntimeError, r"extraction stopped \(ValueError\)"
            ):
                run_extraction(
                    ROOT,
                    root / "failed",
                    root / "failure-stage",
                    specs,
                    origin,
                    tracking,
                    broken,
                )
            self.assertIn(
                "FAILED",
                {
                    run.info.status
                    for run in client.search_runs([experiment.experiment_id])
                },
            )
            with (
                patch(
                    "mlflow.log_params", side_effect=RuntimeError("tracking failure")
                ),
                self.assertRaisesRegex(RuntimeError, "tracking failure"),
            ):
                run_extraction(
                    ROOT,
                    root / "tracking-failed",
                    root / "tracking-stage",
                    specs,
                    origin,
                    tracking,
                    broken,
                )
            self.assertFalse((root / "tracking-failed").exists())
