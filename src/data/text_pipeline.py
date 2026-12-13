"""Text pipeline (Member 1 slot): cleaning, length control and harder variants of the scripts.

- clean(): collapse whitespace;
- first_words(): keep the first 26 words (~10 s of speech at the corpus median rate). Fraudulent scripts are
  longer (median 60 vs 41 words) and word count alone gives AUC 0.96, so every text model sees 26 words;
- VARIANTS: harder versions of the same calls, built from VISHGUARD only, to compare models beyond the
  near-perfect normal score and to detect style shortcuts:
    normal               first 26 words
    sans_ouverture       first sentence removed ("Bonjour, ...", "Attention ! ...") then 26 words
    bruit                simulated ASR errors: lowercase, no punctuation, ~10 % typos, ~5 % dropped words
    sans_ouverture+bruit both
  Models are trained / thresholded on `normal` train / val; the variants are scored on val (to rank models)
  and on test (to report once).
"""
from __future__ import annotations

import random
import re

N_WORDS = 26
SENT = re.compile(r"(?<=[.!?؟])\s+")
PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def first_words(text: str, n: int | None = N_WORDS) -> str:
    return text if n is None else " ".join(text.split()[:n])


def sans_ouverture(text: str) -> str:
    parts = SENT.split(text, maxsplit=1)
    return parts[1] if len(parts) > 1 else text


def bruit(text: str, seed: int, p_typo: float = 0.10, p_drop: float = 0.05) -> str:
    rng = random.Random(seed)
    out = []
    for w in PUNCT.sub(" ", text.lower()).split():
        r = rng.random()
        if r < p_drop:
            continue
        if r < p_drop + p_typo and len(w) > 2:
            i, op, c = rng.randrange(len(w)), rng.choice(["sub", "del", "dup"]), rng.choice(w)
            w = w[:i] + (c if op == "sub" else w[i] * 2 if op == "dup" else "") + w[i + 1:]
        out.append(w)
    return " ".join(out)


VARIANTS = {
    "normal": lambda t, s: t,
    "sans_ouverture": lambda t, s: sans_ouverture(t),
    "bruit": lambda t, s: bruit(t, s),
    "sans_ouverture+bruit": lambda t, s: bruit(sans_ouverture(t), s),
}


def variant_texts(scripts, name: str, n: int = N_WORDS) -> list[str]:
    """All scripts in one variant. The noise seed is the row position in annotations_with_audio.json
    (stable), so a variant is identical on every machine."""
    f = VARIANTS[name]
    return [first_words(f(clean(t), k), n) for k, t in enumerate(scripts)]


def augment(text: str, rng: random.Random) -> str:
    """Training-only augmentation for fine-tuning: drop the opening (30 %) and/or add ASR noise (30 %)."""
    text = clean(text)
    if rng.random() < 0.3:
        text = sans_ouverture(text)
    if rng.random() < 0.3:
        text = bruit(text, rng.randrange(10**9))
    return first_words(text)
