"""Étape 1 : caractéristiques acoustiques « classiques » (MFCC + prosodie).

Pour chaque appel :
- MFCC (20) + deltas + delta-deltas : moyenne et écart-type -> timbre / articulation
- énergie (RMS), centroïde, bande passante, rolloff, platitude spectrale, ZCR
- prosodie : F0 (YIN) moyenne / écart-type / étendue / pente, proportion voisée
- pauses : ratio de silence, nombre de pauses, durée moyenne et max, débit (onsets/s)
- audit : fréquence et canaux du fichier d'origine (pour détecter une fuite d'information)

Usage :
    python extract_handcrafted.py        # appel complet
    python extract_handcrafted.py 10     # 10 premières secondes seulement : neutralise
                                         # le raccourci « durée de l'appel »

Sortie : outputs/handcrafted_features[_crop10].parquet
"""
import sys
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from common import OUT, SR, load_audio, load_metadata, make_splits


def stats(prefix: str, m: np.ndarray) -> dict:
    """Moyenne et écart-type par ligne d'une matrice (n_coeffs, n_frames)."""
    m = np.atleast_2d(m)
    d = {}
    for i, (mu, sd) in enumerate(zip(m.mean(1), m.std(1))):
        d[f"{prefix}{i}_mean"] = float(mu)
        d[f"{prefix}{i}_std"] = float(sd)
    return d


def features(path: str, max_s: float | None = None) -> dict:
    import librosa

    info = sf.info(path)
    y = load_audio(path, max_seconds=max_s)
    dur = len(y) / SR
    f = {"audit_orig_sr": info.samplerate, "audit_orig_channels": info.channels,
         "dur_s": dur}

    # --- spectre / timbre ---
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    f |= stats("mfcc", mfcc)
    f |= stats("dmfcc", librosa.feature.delta(mfcc))
    f |= stats("ddmfcc", librosa.feature.delta(mfcc, order=2))
    rms = librosa.feature.rms(y=y)
    f |= stats("rms", rms)
    f |= stats("centroid", librosa.feature.spectral_centroid(y=y, sr=SR))
    f |= stats("bandwidth", librosa.feature.spectral_bandwidth(y=y, sr=SR))
    f |= stats("rolloff", librosa.feature.spectral_rolloff(y=y, sr=SR))
    f |= stats("flatness", librosa.feature.spectral_flatness(y=y))
    f |= stats("zcr", librosa.feature.zero_crossing_rate(y))

    # --- prosodie : hauteur de voix ---
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=SR)
    voiced = rms[0, : len(f0)] > 0.02 if rms.shape[1] >= len(f0) else np.ones_like(f0, bool)
    f0v = f0[voiced[: len(f0)]]
    if len(f0v) > 10:
        f["f0_mean"], f["f0_std"] = float(np.mean(f0v)), float(np.std(f0v))
        f["f0_range"] = float(np.percentile(f0v, 95) - np.percentile(f0v, 5))
        f["f0_slope"] = float(np.polyfit(np.arange(len(f0v)), f0v, 1)[0])
    else:
        f["f0_mean"] = f["f0_std"] = f["f0_range"] = f["f0_slope"] = 0.0
    f["voiced_ratio"] = float(voiced.mean())

    # --- pauses et débit ---
    # Les appels contiennent du bruit d'ambiance : le « silence » est donc défini
    # relativement au plancher de bruit propre à chaque appel (10e percentile + 6 dB).
    hop = 512
    db = librosa.amplitude_to_db(rms[0], ref=np.max)
    is_speech = db > np.percentile(db, 10) + 6
    speech_s = is_speech.sum() * hop / SR
    gaps, run = [], 0
    for s in is_speech:
        if not s:
            run += 1
        elif run:
            gaps.append(run * hop / SR)
            run = 0
    gaps = np.array(gaps)
    gaps = gaps[gaps > 0.15]  # pause perceptible
    f["silence_ratio"] = 1 - speech_s / dur if dur else 0.0
    f["n_pauses_per_min"] = len(gaps) / dur * 60 if dur else 0.0
    f["pause_mean_s"] = float(gaps.mean()) if len(gaps) else 0.0
    f["pause_max_s"] = float(gaps.max()) if len(gaps) else 0.0
    onsets = librosa.onset.onset_detect(y=y, sr=SR)
    f["onset_rate"] = len(onsets) / speech_s if speech_s else 0.0
    return f


def safe(path: str, max_s: float | None = None) -> dict:
    try:
        return features(path, max_s)
    except Exception as e:  # un fichier corrompu ne doit pas tout arrêter
        print("ERREUR", path, e)
        return {}


if __name__ == "__main__":
    max_s = float(sys.argv[1]) if len(sys.argv) > 1 else None
    suffix = f"_crop{int(max_s)}" if max_s else ""
    meta = make_splits(load_metadata())
    print(f"{len(meta)} appels à traiter")
    t = time.time()
    rows = Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 1), verbose=5)(
        delayed(safe)(p, max_s) for p in meta["path"])
    feats = pd.DataFrame(rows, index=meta.index)
    df = pd.concat([meta, feats], axis=1).dropna(subset=["dur_s"])
    out = OUT / f"handcrafted_features{suffix}.parquet"
    df.to_parquet(out)
    print(f"OK : {df.shape} en {time.time() - t:.0f} s -> {out}")
