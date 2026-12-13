"""Deterministic sequence operations independent of pretrained encoders."""

import numpy as np


def windows(length, size, overlap):
    if length <= 0 or size <= 0 or not 0 <= overlap < size:
        raise ValueError("invalid window dimensions")
    start = 0
    while start < length:
        end = min(start + size, length)
        yield start, end
        if end == length:
            break
        start = end - overlap


def latent_length(length, kernels, strides):
    if len(kernels) != len(strides) or not kernels:
        raise ValueError("invalid convolution configuration")
    for kernel, stride in zip(kernels, strides):
        if kernel <= 0 or stride <= 0:
            raise ValueError("invalid convolution configuration")
        length = (length - kernel) // stride + 1
    return max(0, length)


def compress(sequence, maximum=128):
    sequence = np.asarray(sequence)
    if (
        sequence.ndim != 2
        or not len(sequence)
        or not np.isfinite(sequence).all()
        or maximum < 1
    ):
        raise ValueError("invalid feature sequence")
    edges = np.linspace(0, len(sequence), min(maximum, len(sequence)) + 1, dtype=int)
    regions = list(zip(edges[:-1].tolist(), edges[1:].tolist()))
    result = np.stack([sequence[a:b].mean(axis=0) for a, b in regions]).astype(
        np.float32
    )
    return result, {
        "original_length": len(sequence),
        "compressed_length": len(result),
        "regions": regions,
    }
