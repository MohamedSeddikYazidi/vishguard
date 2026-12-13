"""One epoch of FP32 training or ordered validation over cached tensors."""

from contextlib import contextmanager, nullcontext
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from src.data.splits import canonical
from src.training.metrics import binary_metrics, by_language


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _epoch(
    model,
    batches,
    criterion,
    device,
    *,
    optimizer=None,
    clip=None,
    threshold,
    expected_targets=None,
):
    training = optimizer is not None
    if expected_targets is not None and not training:
        raise ValueError("permutation verification requires training")
    remaining_targets = dict(expected_targets) if expected_targets is not None else None
    target_proof = sha256()
    model.train(training)
    labels, probabilities, losses, examples, gradient_norms = [], [], [], [], []
    validation_logits = []
    data_seconds = 0.0
    synchronize(device)
    started = perf_counter()
    tick = started
    with nullcontext() if training else torch.inference_mode():
        for batch in batches:
            data_seconds += perf_counter() - tick
            if remaining_targets is not None:
                delivered = list(
                    zip(batch["call_ids"], batch["labels"].tolist(), strict=True)
                )
                for call_id, label in delivered:
                    if remaining_targets.pop(call_id, None) != label:
                        raise ValueError(
                            "batch targets differ from the declared label permutation"
                        )
                target_proof.update(canonical(delivered) + b"\n")
            inputs = {name: value.to(device) for name, value in batch["inputs"].items()}
            targets = batch["labels"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs)
            if (
                logits.ndim != 1
                or logits.shape != targets.shape
                or not targets.numel()
                or targets.dtype != torch.float32
                or logits.dtype != torch.float32
                or not ((targets == 0) | (targets == 1)).all()
            ):
                raise ValueError("expected matching FP32 [B] logits and binary targets")
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            batch_losses = criterion(logits, targets)
            if (
                batch_losses.shape != targets.shape
                or not torch.isfinite(batch_losses).all()
            ):
                raise ValueError("expected finite unreduced BCE loss for every sample")
            if training:
                batch_losses.mean().backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip, error_if_nonfinite=True
                )
                optimizer.step()
                gradient_norms.append(float(norm))
            batch_labels = targets.detach().cpu().tolist()
            labels.extend(batch_labels)
            probabilities.extend(logits.detach().sigmoid().cpu().tolist())
            if not training:
                validation_logits.extend(logits.cpu().tolist())
            losses.extend(batch_losses.detach().cpu().tolist())
            examples.extend(
                zip(batch["call_ids"], batch_labels, batch["languages"], strict=True)
            )
            synchronize(device)
            tick = perf_counter()
    if not labels:
        raise ValueError("empty dataloader")
    if remaining_targets:
        raise ValueError("training epoch did not cover all permuted targets")
    labels, probabilities, losses = map(np.asarray, (labels, probabilities, losses))
    result = binary_metrics(labels, probabilities, losses, threshold)
    elapsed = perf_counter() - started
    result.update(
        seconds=elapsed,
        data_loading_seconds=data_seconds,
        samples_per_second=len(labels) / elapsed,
        optimizer_steps=len(gradient_norms),
    )
    if training:
        result.update(
            gradient_norm_before_clipping=float(np.mean(gradient_norms)),
            gradient_norm_max=max(gradient_norms),
            clipping_frequency=float(np.mean(np.asarray(gradient_norms) > clip)),
        )
    if remaining_targets is not None:
        result["target_verification"] = {
            "verified_batches": len(gradient_norms),
            "verified_targets": len(labels),
            "ordered_batches_sha256": target_proof.hexdigest(),
        }
    return (
        result,
        labels,
        probabilities,
        losses,
        examples,
        np.asarray(validation_logits),
    )


def train_one_epoch(
    model,
    batches,
    criterion,
    optimizer,
    device,
    *,
    clip,
    threshold,
    expected_targets=None,
):
    result, *_ = _epoch(
        model,
        batches,
        criterion,
        device,
        optimizer=optimizer,
        clip=clip,
        threshold=threshold,
        expected_targets=expected_targets,
    )
    return result


def validate_epoch(model, batches, criterion, device, *, threshold):
    result, labels, probabilities, losses, examples, logits = _epoch(
        model,
        batches,
        criterion,
        device,
        threshold=threshold,
    )
    if (
        len({example[0] for example in examples}) != len(examples)
        or tuple(examples) != batches.dataset.examples
    ):
        raise ValueError(
            "validation samples differ from frozen manifest order or metadata"
        )
    result["languages"] = by_language(
        labels,
        probabilities,
        losses,
        [example[2] for example in examples],
        threshold,
    )
    return result, {
        "labels": labels,
        "logits": logits,
        "probabilities": probabilities,
        "predictions": (probabilities >= threshold).astype(int),
        "examples": examples,
    }


@contextmanager
def diagnostics(model, attention_batches):
    gates = []
    attention = {}
    handles = []

    def collect_gate(_module, _args, logits):
        gates.append(logits.detach().sigmoid().flatten().cpu())

    def collect_attention(direction, update, args):
        summaries = attention[direction]
        if len(summaries) >= attention_batches:
            return
        query, query_mask, context, context_mask = args
        _, weights = update.attention(
            query,
            context,
            context,
            key_padding_mask=~context_mask,
            need_weights=True,
        )
        valid = weights[query_mask]
        entropy = -torch.special.xlogy(valid, valid).sum(-1)
        mass = valid.max(-1).values
        summaries.append((len(valid), entropy.sum().item(), mass.sum().item()))

    if model.variant == "gated":
        handles.append(model.gate.register_forward_hook(collect_gate))
    if model.variant == "cross_attention" and attention_batches:
        from functools import partial

        for direction in ("text", "audio"):
            update = getattr(model.cross_attention, f"{direction}_update")
            attention[direction] = []
            handles.append(
                update.register_forward_pre_hook(
                    partial(collect_attention, direction),
                )
            )
    report = {}
    try:
        yield report
        if gates:
            values = torch.cat(gates).numpy()
            report["gate"] = {
                "values": len(values),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "quantiles": dict(
                    zip(
                        ("p05", "p50", "p95"),
                        np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
                    )
                ),
                "fraction_at_most_0.05": float(np.mean(values <= 0.05)),
                "fraction_at_least_0.95": float(np.mean(values >= 0.95)),
            }
        for direction, rows in attention.items():
            count = sum(row[0] for row in rows)
            if count:
                report[f"{direction}_query_attention"] = {
                    "batches": len(rows),
                    "valid_queries": count,
                    "mean_entropy_nats": sum(row[1] for row in rows) / count,
                    "mean_maximum_mass": sum(row[2] for row in rows) / count,
                }
    finally:
        for handle in handles:
            handle.remove()
