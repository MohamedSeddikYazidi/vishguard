"""Log a finished ssl_embeddings run to MLflow.

Reads the outputs that src.models.ssl_embeddings already wrote in artifacts/
(result JSON, layer-sweep CSV and PNG) and records them as one MLflow run:
params, final metrics, per-layer metrics (step = layer) and the files.

Usage (from the repo root):
    python -m src.tracking.log_ssl_run --tag xlsr_trim1_norm1
    python -m src.tracking.log_ssl_run --tag xlsr_trim1_norm1 --param top_db=30 --param max_sec=30
    mlflow ui            # then open http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import pandas as pd

MFCC_TRIM_ASLC_AUC = 0.59  # reference baseline from ablation_audio_v3


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def parse_tag(tag: str) -> dict:
    """xlsr_trim1_norm1 -> {encoder: xlsr, trim: 1, normalize: 1}"""
    parts = tag.split("_")
    params = {"encoder": parts[0]}
    for p in parts[1:]:
        if p.startswith("trim"):
            params["trim"] = p[4:]
        elif p.startswith("norm"):
            params["normalize"] = p[4:]
        else:
            params[p] = True
    return params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. xlsr_trim1_norm1 (suffix of the artifact files)")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--experiment", default="vishguard-audio-ssl")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--param", action="append", default=[], help="extra key=value params (repeatable)")
    ap.add_argument("--log-features", action="store_true",
                    help="also upload the .npz features (~360 MB); off by default")
    args = ap.parse_args()

    art = Path(args.artifacts)
    result_path = art / f"ssl_result_{args.tag}.json"
    sweep_csv = art / f"ssl_layer_sweep_{args.tag}.csv"
    sweep_png = art / f"ssl_layer_sweep_{args.tag}.png"
    feats = art / "features" / f"ssl_{args.tag}.npz"
    meta = art / "features" / "ssl_meta.csv"
    split = art / "aslc_dev_test.json"

    if not result_path.exists():
        raise SystemExit(f"missing {result_path} - run src.models.ssl_embeddings first")
    result = json.loads(result_path.read_text(encoding="utf-8"))

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name or args.tag):
        # ---- params
        params = parse_tag(args.tag)
        for k in ("model", "trim", "layer"):
            if k in result:
                params[f"result_{k}" if k == "model" else k] = result[k]
        for kv in args.param:
            k, _, v = kv.partition("=")
            params[k.strip()] = v.strip()
        params["mfcc_trim_baseline_auc"] = MFCC_TRIM_ASLC_AUC
        mlflow.log_params(params)
        mlflow.set_tags({"git_commit": git_commit(), "stage": "ssl_layer_probe", "tag": args.tag})

        # ---- final metrics (ASLC test half, scored once)
        metrics = {}
        for k, v in result.items():
            if k in ("trim", "layer"):
                continue
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                metrics[k] = float(v)
            elif isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                metrics[f"{k}_lo"], metrics[f"{k}_hi"] = float(v[0]), float(v[1])
        if "aslc_test_auc_ci95_lo" in metrics:
            metrics["ci_lo_minus_mfcc"] = metrics["aslc_test_auc_ci95_lo"] - MFCC_TRIM_ASLC_AUC
        mlflow.log_metrics(metrics)

        # ---- per-layer sweep (step = layer index -> line charts in the UI)
        if sweep_csv.exists():
            df = pd.read_csv(sweep_csv)
            layer_col = "layer" if "layer" in df.columns else df.columns[0]
            for _, row in df.iterrows():
                step = int(row[layer_col])
                mlflow.log_metrics(
                    {f"sweep_{c}": float(row[c]) for c in df.columns if c != layer_col},
                    step=step,
                )
            mlflow.log_artifact(str(sweep_csv), artifact_path="sweep")
        else:
            print(f"warning: {sweep_csv} not found, per-layer metrics skipped")

        # ---- files
        for p, sub in ((result_path, "result"), (sweep_png, "sweep"), (meta, "data"), (split, "data")):
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path=sub)
        if args.log_features and feats.exists():
            mlflow.log_artifact(str(feats), artifact_path="features")
        else:
            mlflow.set_tag("features_path", str(feats))

        run = mlflow.active_run()
        print(f"logged run {run.info.run_id} to experiment '{args.experiment}'")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()