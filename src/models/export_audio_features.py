"""Export length-controlled audio embeddings for the fusion model (Member 4).

Writes one file per file-level feature set, aligned by id, plus the baselines every
fusion result must beat (duration only, word count only).

    python -m src.models.export_audio_features                       # 8 s centre crop, layer 16
    python -m src.models.export_audio_features --tag xlsr_trim1_norm1_crop8x1_start --layer 16

Outputs (artifacts/fusion/):
    audio_<tag>_L<layer>.npz   ids (N,), X (N, 2048) float32   - mean+std of the layer, 8 s window
    audio_meta.csv             id, corpus, split, y, language, duration_s, word_count
split values: train / val / test (VishGuard, from src/data/splits.json)
              aslc_dev / aslc_test (from artifacts/aslc_dev_test.json - aslc_test is held out)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.confound_checks import find_aslc_table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlsr_trim1_norm1_crop8x1")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--splits", default="src/data/splits.json")
    ap.add_argument("--annotations", default="data/vishguard/annotations_with_audio.json")
    ap.add_argument("--aslc-csv", default=None)
    ap.add_argument("--out", default="artifacts/fusion")
    args = ap.parse_args()
    art, out = Path(args.artifacts), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    feats = np.load(art / "features" / f"ssl_{args.tag}.npz", allow_pickle=True)["feats"]
    if not 0 <= args.layer < feats.shape[1]:
        raise SystemExit(f"layer {args.layer} out of range (0..{feats.shape[1] - 1})")
    meta = pd.read_csv(art / "features" / "ssl_meta.csv", dtype={"id": str})
    if len(meta) != len(feats):
        raise SystemExit("ssl_meta.csv and the feature file have different lengths")

    # ---- split column
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    id_split = {str(i): k for k in ("train", "val", "test") for i in sp[k]}
    a = json.loads((art / "aslc_dev_test.json").read_text(encoding="utf-8"))
    row_split = {int(i): "aslc_dev" for i in a["dev"]} | {int(i): "aslc_test" for i in a["test"]}
    meta["split"] = [id_split.get(i, "missing") if c == "vishguard" else row_split.get(r, "missing")
                     for r, (i, c) in enumerate(zip(meta["id"], meta["corpus"]))]
    meta["language"] = np.where(meta["corpus"] == "vishguard", meta["dialect"], "ar")

    # ---- baselines: duration and word count
    meta["duration_s"] = np.nan
    meta["word_count"] = np.nan
    ann = {str(r["id"]): r for r in json.loads(Path(args.annotations).read_text(encoding="utf-8"))}
    vg = meta["corpus"] == "vishguard"
    meta.loc[vg, "duration_s"] = [pd.to_numeric(ann.get(i, {}).get("duration"), errors="coerce")
                                  for i in meta.loc[vg, "id"]]
    meta.loc[vg, "word_count"] = [len(str(ann.get(i, {}).get("script", "")).split()) for i in meta.loc[vg, "id"]]
    found = find_aslc_table(args.aslc_csv)
    if found is not None and len(found[1]) == (~vg).sum():
        ac = found[1]
        meta.loc[~vg, "duration_s"] = pd.to_numeric(ac["audio_duration"], errors="coerce").to_numpy()
        if "word_count" in ac.columns:
            meta.loc[~vg, "word_count"] = pd.to_numeric(ac["word_count"], errors="coerce").to_numpy()
    else:
        print("warning: ASLC table not found or wrong length - ASLC duration/word_count left empty")

    n_missing = int((meta["split"] == "missing").sum())
    if n_missing:
        print(f"warning: {n_missing} rows have no split")

    X = feats[:, args.layer, :].astype(np.float32)
    if not np.isfinite(X).all():
        raise SystemExit(f"layer {args.layer} contains NaN/inf")
    feat_path = out / f"audio_{args.tag}_L{args.layer}.npz"
    np.savez(feat_path, ids=meta["id"].to_numpy(), X=X)
    cols = ["id", "corpus", "split", "y", "language", "duration_s", "word_count"]
    meta[cols].to_csv(out / "audio_meta.csv", index=False)

    print(f"saved {feat_path}  X {X.shape}")
    print(f"saved {out / 'audio_meta.csv'}")
    print(meta.groupby(["corpus", "split"]).size().to_string())
    print("\nFor Member 4: join on 'id' (+ 'corpus', since ASLC ids are row numbers). Never tune on "
          "split == 'aslc_test'. Every fusion result must beat duration_s alone and the text-only model.")


if __name__ == "__main__":
    main()