"""Final ranking of every text model (PC + Kaggle) on the shared split: ranked on VALIDATION only, test reported.

    python -m src.evaluation.text_ranking

Reads artifacts/results/text_robustness.csv (src.models.text_models) and text_finetune_*.csv (Kaggle),
plus the 12 team phrases (text_team_phrases.csv on the PC, text_team_phrases_kaggle.csv from Kaggle).
Rule fixed in advance: mean macro-F1 over the 4 text versions on val, then the worst of the 4.
"""
from __future__ import annotations

import glob

import pandas as pd

from src.data.vishguard_meta import ARTIFACTS

R = ARTIFACTS / "results"
VERSIONS = ["normal", "sans_ouverture", "bruit", "sans_ouverture+bruit"]


def phrases() -> dict:
    out = {}
    for f, rename in ((R / "text_team_phrases.csv", lambda c: c), (R / "text_team_phrases_kaggle.csv", lambda c: c.removeprefix("text_"))):
        if f.exists():
            df = pd.read_csv(f)
            for c in df.columns[3:]:
                out[rename(c)] = c, df
    return out


def main() -> None:
    files = [R / "text_robustness.csv"] + [f for f in glob.glob(str(R / "text_finetune_*.csv")) if "quick" not in f]
    r = pd.concat(pd.read_csv(f) for f in files)
    rows = []
    for m, g in r.groupby("model"):
        f1 = {s: g[g.split == s].set_index("variant").macro_f1.reindex(VERSIONS) for s in ("val", "test")}
        rows.append({"model": m, "val_mean": f1["val"].mean(), "val_worst": f1["val"].min(),
                     "test_mean": f1["test"].mean(), "test_worst": f1["test"].min(),
                     "test_normal": f1["test"]["normal"], "threshold": g.threshold.iloc[0]})
    t = pd.DataFrame(rows).sort_values(["val_mean", "val_worst"], ascending=False).reset_index(drop=True)
    t.index += 1
    ph = phrases()
    t["phrases_vishing"] = [
        (lambda c, df: f"{int(((df[c] >= th) & (df.y == 1)).sum())}/8")(*ph[m]) if m in ph else "-"
        for m, th in zip(t.model, t.threshold)]
    print("Ranking on VALIDATION (mean macro-F1 over the 4 versions, then worst); test reported once:\n")
    print(t.round(3).to_string())
    print(f"\n-> final model by the rule: {t.model.iloc[0]}")


if __name__ == "__main__":
    main()
