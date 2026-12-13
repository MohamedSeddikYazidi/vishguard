"""Mask-aware fusion and unimodal controls with one binary logit per call."""

import math

import torch
from torch import nn

from src.features.settings import MODELS

VARIANTS = ("concat", "gated", "cross_attention", "text_only", "audio_only")


def _projection(input_dim, width):
    return nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())


def _project(projection, features, mask):
    if (
        features is None
        or features.ndim != 3
        or features.size(-1) != projection[0].in_features
        or mask is None
        or mask.shape != features.shape[:2]
        or mask.dtype != torch.bool
        or mask.device != features.device
    ):
        raise ValueError("expected [B, L, D] features and a boolean [B, L] mask")
    if not mask.any(dim=1).all():
        raise ValueError(
            "each used modality needs at least one valid position per call"
        )
    return projection(features.masked_fill(~mask.unsqueeze(-1), 0))


def _mean(sequence, mask):
    valid = sequence.masked_fill(~mask.unsqueeze(-1), 0)
    return valid.sum(dim=1) / mask.sum(dim=1, keepdim=True)


def _add_positions(sequence):
    length, width = sequence.shape[1:]
    dimensions = torch.arange(0, width, 2, device=sequence.device, dtype=torch.float32)
    frequencies = torch.exp(dimensions * (-math.log(10000.0) / width))
    angles = torch.arange(length, device=sequence.device)[:, None] * frequencies
    encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width]
    return sequence + encoding.to(sequence.dtype)


class _CrossAttentionUpdate(nn.Module):
    def __init__(self, width, heads, ff_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, ff_dim), nn.GELU(), nn.Linear(ff_dim, width)
        )
        self.output_norm = nn.LayerNorm(width)

    def forward(self, query, query_mask, context, context_mask):
        attended, _ = self.attention(
            query, context, context, key_padding_mask=~context_mask, need_weights=False
        )
        sequence = self.attention_norm(query + attended)
        sequence = self.output_norm(sequence + self.feed_forward(sequence))
        return sequence.masked_fill(~query_mask.unsqueeze(-1), 0)


class _BidirectionalCrossAttention(nn.Module):
    def __init__(self, width, heads, ff_dim):
        super().__init__()
        self.text_update = _CrossAttentionUpdate(width, heads, ff_dim)
        self.audio_update = _CrossAttentionUpdate(width, heads, ff_dim)

    def forward(self, text, text_mask, audio, audio_mask):
        text, audio = _add_positions(text), _add_positions(audio)
        return (
            self.text_update(text, text_mask, audio, audio_mask),
            self.audio_update(audio, audio_mask, text, text_mask),
        )


class VishingClassifier(nn.Module):
    def __init__(
        self,
        variant,
        projection_dim,
        hidden_dims,
        dropout,
        attention_heads,
        attention_ff_dim,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown model variant: {variant}")
        if len(hidden_dims) != 2 or any(
            type(width) is not int or width <= 0
            for width in (projection_dim, *hidden_dims)
        ):
            raise ValueError("expected positive projection width and two hidden widths")
        self.variant = variant
        width = projection_dim
        self.text_projection = (
            None if variant == "audio_only" else _projection(MODELS["text"][2], width)
        )
        self.audio_projection = (
            None if variant == "text_only" else _projection(MODELS["audio"][2], width)
        )
        if variant == "gated":
            self.gate = nn.Linear(2 * width, width)
        if variant == "cross_attention":
            if (
                type(attention_heads) is not int
                or attention_heads <= 0
                or width % attention_heads
                or type(attention_ff_dim) is not int
                or attention_ff_dim <= 0
            ):
                raise ValueError("invalid cross-attention dimensions")
            self.cross_attention = _BidirectionalCrossAttention(
                width, attention_heads, attention_ff_dim
            )

        input_dim = 2 * width if variant in {"concat", "cross_attention"} else width
        first, second = hidden_dims
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, first),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(second, 1),
        )

    def forward(self, *, text=None, text_mask=None, audio=None, audio_mask=None):
        """Consume [B, L, D] sequences with True for valid positions and return [B]."""
        if self.text_projection is None:
            fused = _mean(
                _project(self.audio_projection, audio, audio_mask), audio_mask
            )
        elif self.audio_projection is None:
            fused = _mean(_project(self.text_projection, text, text_mask), text_mask)
        else:
            text = _project(self.text_projection, text, text_mask)
            audio = _project(self.audio_projection, audio, audio_mask)
            if self.variant == "cross_attention":
                text, audio = self.cross_attention(text, text_mask, audio, audio_mask)
            text, audio = _mean(text, text_mask), _mean(audio, audio_mask)
            fused = torch.cat((text, audio), dim=-1)
            if self.variant == "gated":
                gate = self.gate(fused).sigmoid()
                fused = gate * text + (1 - gate) * audio
        return self.classifier(fused).squeeze(-1)


def build_model(config):
    """Build one of the five classifiers from the top-level model configuration."""
    return VishingClassifier(**config)
