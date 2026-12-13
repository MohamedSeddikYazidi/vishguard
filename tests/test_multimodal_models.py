import unittest

import torch
import yaml

from src.data.cached_features import collate_features
from src.data.splits import ROOT
from src.models.multimodal import VARIANTS, build_model

PARAMETER_COUNTS = {
    "concat": 271361,
    "gated": 287873,
    "cross_attention": 536321,
    "text_only": 123521,
    "audio_only": 156289,
}


class MultimodalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "params.yaml").read_bytes())["model"]
        generator = torch.Generator().manual_seed(42)
        cls.samples = [
            {
                "text": torch.randn((lt, 768), generator=generator),
                "audio": torch.randn((la, 1024), generator=generator),
                "label": i,
                "call_id": str(i),
                "language": "en",
            }
            for i, (lt, la) in enumerate(((3, 6), (5, 2)))
        ]

    def _model(self, variant):
        return build_model({**self.config, "variant": variant})

    def test_factory_parameter_counts_and_invalid_config(self):
        self.assertEqual(set(VARIANTS), PARAMETER_COUNTS.keys())
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = self._model(variant)
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertEqual(count, PARAMETER_COUNTS[variant])
        with self.assertRaisesRegex(ValueError, "unknown model variant"):
            self._model("unknown")
        with self.assertRaisesRegex(ValueError, "invalid cross-attention dimensions"):
            build_model(
                {**self.config, "variant": "cross_attention", "attention_heads": 3}
            )

    def test_padding_invariance_with_mixed_lengths_and_nonfinite_padding(self):
        inputs = collate_features(self.samples)["inputs"]
        extended = {}
        for modality in ("text", "audio"):
            mask = inputs[f"{modality}_mask"]
            content = inputs[modality].masked_fill(~mask.unsqueeze(-1), torch.nan)
            extra = content.new_full((2, 3, content.size(-1)), torch.nan)
            extended[modality] = torch.cat((content, extra), dim=1)
            extended[f"{modality}_mask"] = torch.cat(
                (mask, mask.new_zeros((2, 3))), dim=1
            )

        for variant in VARIANTS:
            with self.subTest(variant=variant), torch.no_grad():
                model = self._model(variant).eval()
                baseline = model(**inputs)
                torch.testing.assert_close(model(**extended), baseline)
                single = model(**collate_features(self.samples[:1])["inputs"])
                self.assertEqual(single.shape, (1,))
                torch.testing.assert_close(single, baseline[:1])

    def test_unimodal_controls_ignore_unused_modality_and_mask(self):
        inputs = collate_features(self.samples)["inputs"]
        for variant, used, unused in (
            ("text_only", "text", "audio"),
            ("audio_only", "audio", "text"),
        ):
            with self.subTest(variant=variant), torch.no_grad():
                model = self._model(variant).eval()
                designated = {
                    used: inputs[used],
                    f"{used}_mask": inputs[f"{used}_mask"],
                }
                junk = {unused: torch.tensor(float("nan")), f"{unused}_mask": None}
                torch.testing.assert_close(
                    model(**designated), model(**inputs), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    model(**designated, **junk), model(**designated), atol=0, rtol=0
                )

    def test_rejects_invalid_used_mask(self):
        inputs = collate_features(self.samples)["inputs"]
        model = self._model("cross_attention")
        with self.assertRaisesRegex(ValueError, "boolean"):
            model(**{**inputs, "text_mask": inputs["text_mask"].float()})
        with self.assertRaisesRegex(ValueError, "at least one valid position"):
            model(**{**inputs, "audio_mask": torch.zeros_like(inputs["audio_mask"])})

    def _check_forward_backward(self, device):
        for variant in VARIANTS:
            with self.subTest(variant=variant, device=device):
                batch = collate_features(self.samples)
                inputs = {
                    name: value.to(device).requires_grad_(value.is_floating_point())
                    for name, value in batch["inputs"].items()
                }
                model = self._model(variant).to(device)
                logits = model(**inputs)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.square().mean().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                for modality in ("text", "audio"):
                    grad = inputs[modality].grad
                    if (
                        variant in {"text_only", "audio_only"}
                        and variant != f"{modality}_only"
                    ):
                        self.assertIsNone(grad)
                    else:
                        self.assertIsNotNone(grad)
                        self.assertTrue(torch.isfinite(grad).all())
                        mask = inputs[f"{modality}_mask"]
                        self.assertGreater(torch.count_nonzero(grad[mask]).item(), 0)
                        self.assertEqual(torch.count_nonzero(grad[~mask]).item(), 0)

    def test_cpu_forward_backward(self):
        self._check_forward_backward("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_forward_backward(self):
        self._check_forward_backward("cuda")
