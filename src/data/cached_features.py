"""Read strictly validated Phase 1 features for train and validation."""

import torch
from safetensors import safe_open
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.data.multimodal import frozen_samples
from src.data.splits import ROOT
from src.features.extract import identity, shard_specs, validate_cache
from src.features.settings import directories, settings


class CachedFeatureDataset(Dataset):
    """Join selected modalities by call ID and read immutable cache shards."""

    def __init__(self, partition, *, root=ROOT, modalities=("text", "audio")):
        if partition not in {"train", "val"}:
            raise ValueError("cached feature datasets support train and val partitions")
        modalities = tuple(modalities)
        if modalities not in {("text",), ("audio",), ("text", "audio")}:
            raise ValueError("expected text, audio, or both modalities in order")

        cfg, split = settings(root / "params.yaml")
        samples = frozen_samples(root, split, partitions=(partition,))[partition]
        self.examples = tuple((s["id"], s["label"], s["language"]) for s in samples)
        self._paths = {}
        self.cache_fingerprints = {}
        for modality in modalities:
            directory, _ = directories(root, cfg, modality, partition, smoke=False)
            origin = identity(root, cfg, split, modality, partition, smoke=False)
            specs = list(shard_specs(samples, origin))
            index = validate_cache(directory, specs, origin)
            self.cache_fingerprints[modality] = index["fingerprint"]
            self._paths[modality] = {
                sample["id"]: directory / f"{name}.safetensors"
                for name, batch, _ in specs
                for sample in batch
            }

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        call_id, label, language = self.examples[index]
        sample = {"call_id": call_id, "label": label, "language": language}
        for modality, paths in self._paths.items():
            with safe_open(paths[call_id], framework="pt", device="cpu") as shard:
                sample[modality] = shard.get_tensor(call_id)
        return sample


def collate_features(samples):
    """Return model inputs, float32 targets and logging metadata for a batch."""
    if not samples:
        raise ValueError("cannot collate an empty batch")

    inputs = {}
    for modality in ("text", "audio"):
        if not any(modality in sample for sample in samples):
            continue
        if not all(modality in sample for sample in samples):
            raise ValueError("batch samples have inconsistent modalities")
        sequences = [s[modality] for s in samples]
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        padded = pad_sequence(sequences, batch_first=True)
        inputs[modality] = padded
        inputs[f"{modality}_mask"] = torch.arange(padded.size(1)) < lengths[:, None]
    if not inputs:
        raise ValueError("batch requires at least one modality")
    return {
        "inputs": inputs,
        "labels": torch.tensor([s["label"] for s in samples], dtype=torch.float32),
        "call_ids": [s["call_id"] for s in samples],
        "languages": [s["language"] for s in samples],
    }
