"""Frozen encoder adapters; importing this module never downloads weights."""

import math
from contextlib import nullcontext

import numpy as np
from scipy.signal import resample_poly

from src.features.sequences import latent_length, windows


def freeze(model, device):
    model.requires_grad_(False)
    model.eval()
    return model.to(device)


def text_sequence(
    text,
    tokenizer,
    model,
    device="cuda",
    size=512,
    overlap=64,
    batch_size=4,
    count_chunks=None,
    timings=None,
):
    import torch

    measure = timings.measure if timings is not None else lambda *_: nullcontext()
    with measure("preprocessing"):
        content = tokenizer(text, add_special_tokens=False)["input_ids"]
        capacity = size - tokenizer.num_special_tokens_to_add(pair=False)
        if not content:
            raise ValueError("empty token sequence")
        sums = np.zeros((len(content), model.config.hidden_size), dtype=np.float32)
        counts = np.zeros(len(content), dtype=np.int32)
        spans = list(windows(len(content), capacity, overlap))
    freeze(model, device)
    sync = (lambda: torch.cuda.synchronize(device)) if device == "cuda" else None
    if count_chunks is not None:
        count_chunks(len(spans))
    for index in range(0, len(spans), batch_size):
        group = spans[index : index + batch_size]
        with measure("preprocessing"):
            encoded = [
                tokenizer.build_inputs_with_special_tokens(content[a:b])
                for a, b in group
            ]
            width = max(map(len, encoded))
            ids = [
                row + [tokenizer.pad_token_id] * (width - len(row)) for row in encoded
            ]
            masks = [[1] * len(row) + [0] * (width - len(row)) for row in encoded]
            inputs = {
                "input_ids": torch.tensor(ids, device=device),
                "attention_mask": torch.tensor(masks, device=device),
            }
        with measure("inference", sync), torch.inference_mode():
            output = model(**inputs).last_hidden_state
        # XLM-R wraps each single sequence in one BOS and one EOS token.
        for row, (start, end) in enumerate(group):
            vectors = output[row, 1 : 1 + end - start].float().cpu().numpy()
            if len(encoded[row]) != end - start + 2 or vectors.shape != (
                end - start,
                model.config.hidden_size,
            ):
                raise ValueError("text hidden sequence shape mismatch")
            sums[start:end] += vectors
            counts[start:end] += 1
    return sums / counts[:, None]


def waveform(path, rate=16000):
    import soundfile as sf

    values, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid decoded waveform")
    values = values.mean(axis=1)
    divisor = math.gcd(source_rate, rate)
    values = resample_poly(values, rate // divisor, source_rate // divisor).astype(
        np.float32
    )
    if not np.isfinite(values).all():
        raise ValueError("nonfinite resampled waveform")
    return values


def audio_sequence(
    values,
    processor,
    model,
    device="cuda",
    rate=16000,
    seconds=20,
    overlap=2,
    count_chunks=None,
    timings=None,
):
    import torch

    kernels, strides = model.config.conv_kernel, model.config.conv_stride
    stride = math.prod(strides)
    # Chunk origins are aligned to the convolution lattice, not arbitrary samples.
    size = int(seconds * rate) // stride * stride
    shared = int(overlap * rate) // stride * stride
    length = latent_length(len(values), kernels, strides)
    if not length:
        raise ValueError("recording shorter than convolution receptive field")
    sums = np.zeros((length, model.config.hidden_size), dtype=np.float32)
    counts = np.zeros(length, dtype=np.int32)
    freeze(model, device)
    measure = timings.measure if timings is not None else lambda *_: nullcontext()
    sync = (lambda: torch.cuda.synchronize(device)) if device == "cuda" else None
    for start, end in windows(len(values), size, shared):
        n = latent_length(end - start, kernels, strides)
        if not n:
            raise ValueError("final audio chunk too short")
        with measure("preprocessing"):
            batch = processor(
                values[start:end],
                sampling_rate=rate,
                return_tensors="pt",
                padding=False,
            )
            inputs = {k: v.to(device) for k, v in batch.items()}
        if count_chunks is not None:
            count_chunks(1)
        with measure("inference", sync), torch.inference_mode():
            output = model(**inputs).last_hidden_state
        vectors = output[0].float().cpu().numpy()
        if vectors.shape != (n, model.config.hidden_size):
            raise ValueError("audio latent length mismatch")
        offset = start // stride
        sums[offset : offset + n] += vectors
        counts[offset : offset + n] += 1
    if not counts.all():
        raise ValueError("uncovered latent frames")
    return sums / counts[:, None]


def load_encoder(modality, cfg, extract, timings=None):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.manual_seed(extract["seed"])
    args = (cfg["model_id"],)
    options = {"revision": cfg["revision"], "trust_remote_code": False}
    processor = (
        AutoTokenizer if modality == "text" else AutoFeatureExtractor
    ).from_pretrained(*args, **options)
    model = AutoModel.from_pretrained(
        *args, **options, dtype=torch.float32, use_safetensors=modality == "text"
    )
    if model.config.hidden_size != cfg["hidden_dimension"]:
        raise ValueError("checkpoint hidden dimension mismatch")
    freeze(model, "cuda")

    def encode(sample):
        chunks = []
        if modality == "text":
            sequence = text_sequence(
                sample["text"],
                processor,
                model,
                size=cfg["maximum_tokens"],
                overlap=cfg["overlap"],
                batch_size=extract["text_batch_size"],
                count_chunks=chunks.append,
                timings=timings,
            )
        else:
            rate = cfg["sampling_rate"]
            with (
                timings.measure("preprocessing")
                if timings is not None
                else nullcontext()
            ):
                values = waveform(sample["audio"], rate)
            sequence = audio_sequence(
                values,
                processor,
                model,
                rate=rate,
                seconds=cfg["chunk_seconds"],
                overlap=cfg["overlap_seconds"],
                count_chunks=chunks.append,
                timings=timings,
            )
        return sequence, sum(chunks)

    return encode
