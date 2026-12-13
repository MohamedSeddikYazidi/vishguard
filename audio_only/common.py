"""Utilitaires partagés pour la branche « audio seul » de VISHGUARD."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "vishguard"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

SR = 16_000  # fréquence cible pour tous les modèles
SEED = 42


def load_metadata() -> pd.DataFrame:
    """Une ligne par appel : id, chemin audio, label (1 = vishing), langue, lot."""
    recs = json.loads((DATA / "annotations_with_audio.json").read_text(encoding="utf-8"))
    rows = []
    for r in recs:
        path = DATA / "audio" / f"{r['id']}.wav"
        if not path.exists():
            continue
        rows.append({
            "id": r["id"],
            "path": str(path),
            "label": int(r["type"] == "fraudulent"),
            "language": r["language"],
            "lot": r["id"].split("_")[0],
            "duration": r.get("duration"),
        })
    return pd.DataFrame(rows)


def load_audio(path: str, max_seconds: float | None = None) -> np.ndarray:
    """Charge un WAV, le convertit en mono 16 kHz et normalise son amplitude."""
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, duration=max_seconds)
    peak = np.abs(y).max()
    return y / peak if peak > 0 else y


def make_splits(meta: pd.DataFrame) -> pd.DataFrame:
    """Deux protocoles de découpage :
    - split_random : 70/15/15 stratifié langue × classe (protocole officiel du dataset) ;
    - split_lot : découpage par lot (un lot entier reste dans un seul ensemble),
      plus sévère, il teste la généralisation à des scénarios jamais vus.
    """
    from sklearn.model_selection import train_test_split

    meta = meta.copy()
    strat = meta["language"] + "_" + meta["label"].astype(str)
    tr, tmp = train_test_split(meta.index, test_size=0.30, stratify=strat, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat[tmp], random_state=SEED)
    meta.loc[tr, "split_random"] = "train"
    meta.loc[va, "split_random"] = "val"
    meta.loc[te, "split_random"] = "test"

    lots = sorted(meta["lot"].unique(), key=lambda s: int(s[3:]))
    rng = np.random.default_rng(SEED)
    lots = list(rng.permutation(lots))
    n = len(lots)
    n_te = max(1, round(0.15 * n))
    n_va = max(1, round(0.15 * n))
    te_lots, va_lots = set(lots[:n_te]), set(lots[n_te:n_te + n_va])
    meta["split_lot"] = np.where(meta["lot"].isin(te_lots), "test",
                         np.where(meta["lot"].isin(va_lots), "val", "train"))
    return meta


# ---------- Extraits de 15 s (Deep Learning avancé, entraînement sur GPU Kaggle) ----------
CLIPS = DATA / "clips15"                     # <id>.flac : 15 premières secondes, mono 16 kHz
SPLITS_AUDIO = DATA / "splits_audio.csv"     # id, label, langue, lot, durée, split_random, split_lot


def load_vishguard_audio() -> pd.DataFrame:
    """Métadonnées + découpages. Sur le PC : recalculés depuis le dataset original ;
    sur Kaggle (pas de dossier audio/) : lus dans splits_audio.csv (même découpage)."""
    if (DATA / "audio").exists():
        meta = make_splits(load_metadata()).drop(columns="path")
    else:
        meta = pd.read_csv(SPLITS_AUDIO)
    meta["clip_path"] = [str(CLIPS / f"{i}.flac") for i in meta.id]
    return meta.reset_index(drop=True)


def load_clip(path: str) -> np.ndarray:
    """Extrait de 15 s (déjà mono 16 kHz, amplitude normalisée)."""
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return y


def fingerprint(ids) -> str:
    """Empreinte d'une liste d'appels (pour vérifier que le découpage est identique partout)."""
    import hashlib
    return hashlib.md5(",".join(sorted(ids)).encode()).hexdigest()[:12]
