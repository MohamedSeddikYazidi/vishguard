"""Shared PyTorch Dataset for VISHGUARD (text + audio + labels).

Contract for every team member:
  * records come from data/vishguard/annotations_with_audio.json
  * membership of train/val/test comes ONLY from src/data/splits.json
  * audio path is built from the record id: audio/{id}.wav
    (the `metadata.audio_path` field in the JSON is wrong for our layout, ignore it)
  * audio is returned as mono float32 at 16 kHz, optionally normalized

Usage:
    from src.data.dataset import VishGuardDataset, collate_fn
    ds = VishGuardDataset("train")
    dl = torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=collate_fn)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

LANG2ID = {"en": 0, "fr": 1, "ar": 2}
PERSUASION = ["urgency", "scarcity", "threat", "authority", "reward"]


class VishGuardDataset(Dataset):
    def __init__(
        self,
        split: str,
        root: str | Path = "data/vishguard",
        splits_path: str | Path = "src/data/splits.json",
        annotations: str = "annotations_with_audio.json",
        sample_rate: int = 16_000,
        load_audio: bool = True,
        max_seconds: float = 40.0,
        normalize: bool = True,
        skip_missing: bool = True,
    ):
        assert split in {"train", "val", "test"}, split
        root = Path(root)
        all_records = json.loads((root / annotations).read_text(encoding="utf-8"))

        # Stable label vocabularies, built from ALL records so they never depend on the split.
        self.emotions = sorted({e for r in all_records for e in (r.get("emotion") or [])})

        wanted = set(json.loads(Path(splits_path).read_text(encoding="utf-8"))[split])
        records = [r for r in all_records if r["id"] in wanted]

        self.audio_dir = root / "audio"
        self.load_audio = load_audio
        if load_audio and skip_missing:
            present = [r for r in records if (self.audio_dir / f"{r['id']}.wav").exists()]
            if len(present) < len(records):
                warnings.warn(
                    f"[{split}] {len(records) - len(present)} of {len(records)} audio files are missing; "
                    "they are skipped. Results are NOT comparable with teammates who have the full audio."
                )
            records = present

        self.records = records
        self.sample_rate = sample_rate
        self.max_samples = int(max_seconds * sample_rate)
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.records)

    def _load_audio(self, rec_id: str) -> torch.Tensor:
        data, sr = sf.read(self.audio_dir / f"{rec_id}.wav", dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.mean(axis=1))  # mono
        if sr != self.sample_rate:
            wav = AF.resample(wav, sr, self.sample_rate)
        wav = wav[: self.max_samples]
        if self.normalize:
            wav = (wav - wav.mean()) / (wav.std() + 1e-7)
        return wav

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        persuasion = torch.zeros(len(PERSUASION))
        for p in r.get("persuasion_patterns") or []:
            if p in PERSUASION:
                persuasion[PERSUASION.index(p)] = 1.0
        emotion = torch.zeros(len(self.emotions))
        for e in r.get("emotion") or []:
            emotion[self.emotions.index(e)] = 1.0

        item = {
            "id": r["id"],
            "text": r["script"],
            "language": r["language"],
            "lang_id": LANG2ID[r["language"]],
            "label": int(r["type"] == "fraudulent"),
            "persuasion": persuasion,  # only meaningful on fraud calls (all zeros for legit)
            "emotion": emotion,
        }
        if self.load_audio:
            item["audio"] = self._load_audio(r["id"])
        return item


def collate_fn(batch: list[dict]) -> dict:
    out = {
        "id": [b["id"] for b in batch],
        "text": [b["text"] for b in batch],
        "language": [b["language"] for b in batch],
        "lang_id": torch.tensor([b["lang_id"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
        "persuasion": torch.stack([b["persuasion"] for b in batch]),
        "emotion": torch.stack([b["emotion"] for b in batch]),
    }
    if "audio" in batch[0]:
        lengths = torch.tensor([b["audio"].numel() for b in batch])
        audio = torch.zeros(len(batch), int(lengths.max()))
        mask = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
        for k, b in enumerate(batch):
            audio[k, : lengths[k]] = b["audio"]
            mask[k, : lengths[k]] = 1
        out.update(audio=audio, audio_mask=mask, audio_len=lengths)
    return out