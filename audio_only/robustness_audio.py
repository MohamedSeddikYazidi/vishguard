"""Versions plus difficiles des appels, construites à partir de VISHGUARD uniquement (aucune donnée externe).

Le test officiel est presque parfait (F1 ≈ 0,99) : il ne permet plus de départager les modèles, ni de voir
s'ils s'appuient sur des artefacts de génération. Dans les annotations, les « comportements »
(long_silence, interruptions, irregular_speech) n'existent que dans les appels de vishing : ils ont été
ajoutés à la génération. On vérifie donc si un modèle reconnaît encore le vishing sans ces indices.

Chaque version part de l'extrait de 15 s (mono 16 kHz) et rend une fenêtre de 10 s :
- normal         : secondes 0 → 10 (comme partout dans le projet) ;
- sans_silences  : toutes les pauses sont raccourcies à 0,15 s, puis 10 s ;
- telephone      : ligne téléphonique (8 kHz, bande 300–3 400 Hz, compression μ-law 8 bits) ;
- bruit          : bruit blanc ajouté, rapport signal/bruit 10 dB (graine = identifiant de l'appel) ;
- decale         : secondes 3 → 13 (le début de l'appel n'est plus vu).

Les modèles sont entraînés et réglés (seuil, couche, époque) sur la version normale de train/validation ;
les autres versions servent à les évaluer sur la validation (pour classer) et sur le test (pour annoncer).
"""
import zlib

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16_000
WIN = 10
MAX_GAP = 0.15


def seed_of(call_id: str) -> int:
    return zlib.crc32(call_id.encode())


def window(y: np.ndarray, start_s: float = 0.0) -> np.ndarray:
    a = int(start_s * SR)
    return y[a:a + WIN * SR]


def speech_mask(y: np.ndarray, hop=256, frame=1024) -> np.ndarray:
    """Parole / silence par échantillon. Le silence est défini par rapport au plancher de bruit
    de l'appel (10e percentile + 6 dB), comme dans extract_handcrafted.py."""
    n = 1 + max(0, len(y) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt((y[np.minimum(idx, len(y) - 1)] ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / rms.max())
    speech = db > np.percentile(db, 10) + 6
    mask = np.repeat(speech, hop)[:len(y)]
    return np.pad(mask, (0, len(y) - len(mask)), mode="edge")


def sans_silences(y: np.ndarray) -> np.ndarray:
    """Raccourcit chaque pause à MAX_GAP secondes (la parole est gardée telle quelle)."""
    m = speech_mask(y)
    keep = m.copy()
    edges = np.flatnonzero(np.diff(np.r_[1, m.astype(int), 1]))   # débuts / fins de silences
    for a, b in zip(edges[::2], edges[1::2]):
        keep[a + int(MAX_GAP * SR):b] = False                         # garde MAX_GAP s de chaque pause
    return y[keep]


_SOS = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")


def telephone(y: np.ndarray) -> np.ndarray:
    y8 = sosfiltfilt(_SOS, resample_poly(y, 1, 2))
    y8 = y8 / (np.abs(y8).max() + 1e-9)
    mu = 255.0
    q = np.round((np.sign(y8) * np.log1p(mu * np.abs(y8)) / np.log1p(mu) + 1) / 2 * mu)   # 8 bits
    y8 = np.sign(q / mu * 2 - 1) * ((1 + mu) ** np.abs(q / mu * 2 - 1) - 1) / mu
    return resample_poly(y8, 2, 1).astype(np.float32)


def bruit(y: np.ndarray, seed: int, snr_db: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.mean(y[speech_mask(y)] ** 2) if speech_mask(y).any() else np.mean(y ** 2)
    return (y + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(y))).astype(np.float32)


VARIANTS = {
    "normal": lambda y, s: window(y),
    "sans_silences": lambda y, s: window(sans_silences(y)),
    "telephone": lambda y, s: telephone(window(y)),
    "bruit": lambda y, s: bruit(window(y), s),
    "decale": lambda y, s: window(y, 3.0),
}


def variant(y15: np.ndarray, name: str, call_id: str) -> np.ndarray:
    return VARIANTS[name](y15, seed_of(call_id)).astype(np.float32)


# ---------- augmentation pour le fine-tuning (train uniquement) ----------
def insert_silences(y: np.ndarray, rng) -> np.ndarray:
    """Insère 1 à 2 pauses de 0,4 à 1,5 s (bruit de fond très faible) : les appels légitimes
    en ont aussi, pour que le modèle ne puisse pas apprendre « pause longue = vishing »."""
    floor = np.std(y[~speech_mask(y)]) if (~speech_mask(y)).any() else 1e-3
    for _ in range(rng.integers(1, 3)):
        k = rng.integers(0, len(y))
        gap = rng.normal(0, floor, int(rng.uniform(0.4, 1.5) * SR)).astype(np.float32)
        y = np.concatenate([y[:k], gap, y[k:]])
    return y


def augment(y15: np.ndarray, label: int, rng) -> np.ndarray:
    """Une version aléatoire d'un appel d'entraînement (10 s).

    Pauses : dans 40 % des cas, on les retire OU on en insère, quelle que soit la classe. Le test du
    modèle actuel (robustness_current.py) a montré que retirer les pauses fait passer des appels légitimes
    pour du vishing : la structure des pauses ne doit donc plus renseigner sur la classe."""
    r = rng.random()
    if r < 0.2:
        y15 = sans_silences(y15)
    elif r < 0.4:
        y15 = insert_silences(y15, rng)
    start = rng.uniform(0, max(0.0, min(5.0, len(y15) / SR - WIN)))
    y = window(y15, start)
    if rng.random() < 0.3:
        y = telephone(y)
    if rng.random() < 0.3:
        y = bruit(y, int(rng.integers(1 << 31)), snr_db=rng.uniform(5, 20))
    if len(y) < WIN * SR:
        y = np.pad(y, (0, WIN * SR - len(y)))
    return y.astype(np.float32)
