import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.cached_features import CachedFeatureDataset, collate_features
from src.data.multimodal import frozen_samples
from src.data.splits import ROOT, canonical, digest
from src.features.cache import write_shard
from src.features.extract import identity, shard_specs, validate_cache
from src.features.settings import directories, settings


class CachedFeatureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for path in (
            "params.yaml",
            "src/features/encoders.py",
            "src/features/sequences.py",
        ):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)

        self.params = self.root / "params.yaml"
        self.cfg, self.split = settings(self.params)
        annotation = self.root / self.split["dataset_path"]
        (annotation.parent / "audio").mkdir(parents=True)
        self.members = {"train": ["z", "a"], "val": ["b"], "test": ["c"]}
        rows = []
        for i, call_id in enumerate(("a", "b", "c", "z")):
            path = f"audio/{call_id}.wav"
            # Strict validation hashes these bytes but never decodes the fixture.
            (annotation.parent / path).write_bytes(call_id.encode())
            rows.append(
                {
                    "id": call_id,
                    "script": f"Fixture {call_id}",
                    "type": "fraudulent" if i % 2 else "legitimate",
                    "language": ("ar", "fr", "en", "en")[i],
                    "audio_path": path,
                }
            )
        annotation.write_bytes(canonical(rows))

        split_dir = self.root / self.split["output_dir"]
        split_dir.mkdir(parents=True)
        hashes = {}
        for partition, members in self.members.items():
            csv = ("sample_id\n" + "\n".join(members) + "\n").encode()
            (split_dir / f"{partition}_ids.csv").write_bytes(csv)
            hashes[partition] = digest(csv)
        (split_dir / "split_metadata.json").write_bytes(
            canonical(
                {
                    "dataset_version": "v1",
                    "split_version": "v2",
                    "dataset_sha256": digest(annotation.read_bytes()),
                    "config_sha256": digest(canonical(self.split)),
                    "manifest_sha256": hashes,
                    "actual_sizes": {k: len(v) for k, v in self.members.items()},
                }
            )
        )
        self.samples = frozen_samples(self.root, self.split)
        for partition in ("train", "val"):
            for modality in ("text", "audio"):
                self._write_cache(modality, partition)

    def _write_cache(self, modality, partition):
        directory, _ = directories(self.root, self.cfg, modality, partition, False)
        origin = identity(self.root, self.cfg, self.split, modality, partition, False)
        specs = list(shard_specs(self.samples[partition], origin))
        width = self.cfg[modality]["hidden_dimension"]
        for name, batch, expected in specs:
            tensors, metadata = {}, {}
            for sample in reversed(batch):
                key = sample["id"]
                length = (2 if key == "z" else 3) + (modality == "audio")
                tensors[key] = np.full((length, width), ord(key), dtype=np.float32)
                metadata[key] = {
                    "original_length": length,
                    "compressed_length": length,
                    "regions": [[i, i + 1] for i in range(length)],
                    "chunks": 1,
                }
            write_shard(directory, name, tensors, expected, metadata)
        index = validate_cache(directory, specs, origin, require_index=False)
        (directory / "index.json").write_bytes(canonical(index))

    def test_frozen_id_join_and_independent_dynamic_padding(self):
        train = CachedFeatureDataset("train", root=self.root)
        loader = DataLoader(train, batch_size=2, collate_fn=collate_features)
        batch = next(iter(loader))
        self.assertEqual(batch["call_ids"], ["z", "a"])
        self.assertEqual(batch["languages"], ["en", "ar"])
        self.assertEqual(batch["labels"].dtype, torch.float32)
        self.assertEqual(batch["labels"].tolist(), [1, 0])
        inputs = batch["inputs"]
        self.assertEqual(inputs["text"].shape, (2, 3, 768))
        self.assertEqual(inputs["audio"].shape, (2, 4, 1024))
        self.assertEqual(
            inputs["text_mask"].tolist(), [[True, True, False], [True] * 3]
        )
        self.assertEqual(
            inputs["audio_mask"].tolist(), [[True] * 3 + [False], [True] * 4]
        )
        for modality in ("text", "audio"):
            mask = inputs[f"{modality}_mask"]
            self.assertEqual(mask.dtype, torch.bool)
            self.assertTrue(torch.all(inputs[modality][0, mask[0]] == ord("z")))
            self.assertTrue(torch.all(inputs[modality][1, mask[1]] == ord("a")))
            self.assertEqual(torch.count_nonzero(inputs[modality][~mask]).item(), 0)
        val = CachedFeatureDataset("val", root=self.root)
        self.assertEqual([val[i]["call_id"] for i in range(len(val))], ["b"])
        with self.assertRaisesRegex(ValueError, "train and val"):
            CachedFeatureDataset("test", root=self.root)

    def test_loader_rejects_changed_inputs_and_bad_completion_index(self):
        audio = self.samples["train"][0]["audio"]
        original = audio.read_bytes()
        audio.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "stale or corrupt shard"):
            CachedFeatureDataset("train", root=self.root)
        audio.write_bytes(original)

        directory, _ = directories(self.root, self.cfg, "text", "val", False)
        path = directory / "index.json"
        index = json.loads(path.read_bytes())
        index["calls"] += 1
        path.write_bytes(canonical(index))
        with self.assertRaisesRegex(ValueError, "invalid completion index"):
            CachedFeatureDataset("val", root=self.root)

    def test_unimodal_dataset_ignores_unused_cache(self):
        audio = self.samples["train"][0]["audio"]
        audio.write_bytes(b"changed")
        text = CachedFeatureDataset("train", root=self.root, modalities=("text",))
        batch = next(iter(DataLoader(text, batch_size=2, collate_fn=collate_features)))
        self.assertEqual(set(batch["inputs"]), {"text", "text_mask"})
        self.assertEqual(set(text.cache_fingerprints), {"text"})
        with self.assertRaisesRegex(ValueError, "stale or corrupt shard"):
            CachedFeatureDataset("train", root=self.root, modalities=("audio",))

    def test_model_configuration_is_outside_feature_identity(self):
        params = yaml.safe_load(self.params.read_bytes())
        params["model"].update(
            variant="cross_attention", projection_dim=64, dropout=0.2
        )
        self.params.write_bytes(canonical(params))
        for partition in ("train", "val"):
            dataset = CachedFeatureDataset(partition, root=self.root)
            for modality in ("text", "audio"):
                origin = identity(
                    self.root, self.cfg, self.split, modality, partition, False
                )
                self.assertEqual(
                    dataset.cache_fingerprints[modality], digest(canonical(origin))
                )
