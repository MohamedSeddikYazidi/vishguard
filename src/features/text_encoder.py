"""Frozen multilingual sentence encoder (multilingual-e5) for the text branch (Member 1 slot).

Vectors: "query: " prefix, masked mean pooling over tokens, L2-normalised, max 128 tokens.
Cached per (model, variant) in artifacts/features/text_<model>_<variant>.npz  (ids, X), so the CPU cost
(e5-large: ~20 min per variant) is paid once.
"""
from __future__ import annotations

import time

import numpy as np

from src.data.text_pipeline import variant_texts
from src.data.vishguard_meta import ARTIFACTS

E5 = {"e5-small": "intfloat/multilingual-e5-small", "e5-base": "intfloat/multilingual-e5-base",
      "e5-large": "intfloat/multilingual-e5-large"}


def encode(texts, model_name: str, bs: int = 32, device: str | None = None) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    prefix = "query: " if "e5" in model_name else ""
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok([prefix + t for t in texts[i:i + bs]], padding=True, truncation=True,
                    max_length=128, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy())
    return np.vstack(out)


def e5_features(df, key: str, variant: str) -> np.ndarray:
    """(N, D) e5 vectors of every call of `df` (annotations order) in one text variant, cached."""
    f = ARTIFACTS / "features" / f"text_{key}_{variant}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["ids"]) == list(df.id):
            return z["X"]
    t0 = time.time()
    X = encode(variant_texts(df.script, variant), E5[key])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, ids=df.id.to_numpy(), X=X)
    print(f"  {key} {variant}: encoded in {time.time() - t0:.0f} s -> {f}", flush=True)
    return X
