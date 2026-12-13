"""Utilitaires de la branche « texte seul ».

Réutilise EXACTEMENT les mêmes découpages que la branche audio (audio_only/common.py),
pour que les résultats soient comparables et que la fusion soit possible ensuite.
"""
import re

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import importlib.util  # noqa: E402

# Chargé sous un autre nom : les deux branches ont chacune un « common.py ».
_spec = importlib.util.spec_from_file_location("audio_common", ROOT / "audio_only" / "common.py")
_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_audio)
SEED, load_metadata, make_splits = _audio.SEED, _audio.load_metadata, _audio.make_splits

DATA = ROOT / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

def clean(text: str) -> str:
    """Espaces, tabulations et retours à la ligne multiples → un seul espace."""
    return re.sub(r"\s+", " ", str(text)).strip()


def first_words(text: str, n: int | None) -> str:
    """Les n premiers mots : équivalent texte de la fenêtre de 10 s de l'audio."""
    return text if n is None else " ".join(text.split()[:n])


SPLITS_CSV = DATA / "vishguard" / "splits_texte.csv"


def load_vishguard() -> pd.DataFrame:
    """Transcriptions + découpages. Sans les fichiers audio (ex. Google Colab, où seules les
    transcriptions sont envoyées), on relit les découpages exportés dans splits_texte.csv :
    ce sont exactement les mêmes appels dans train / validation / test."""
    if (DATA / "vishguard" / "audio").exists():
        meta = make_splits(load_metadata())
    else:
        meta = pd.read_csv(SPLITS_CSV)
    tdir = DATA / "vishguard" / "transcripts"
    meta["text"] = [clean((tdir / f"{i}.txt").read_text(encoding="utf-8")) for i in meta.id]
    return meta.reset_index(drop=True)


def words_for_seconds(vg: pd.DataFrame, seconds: float = 10) -> int:
    """Nombre de mots prononcés en `seconds` secondes (débit médian du corpus)."""
    rate = (vg.text.str.split().str.len() / vg.duration).median()
    return int(round(rate * seconds))
