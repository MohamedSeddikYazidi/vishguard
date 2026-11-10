# %% [markdown]
# # 00 - VISHGUARD quick EDA (labels, text, audio metadata, shortcut checks, ASLC-448)
# Run from the repo root. Each `# %%` block is a VS Code / Jupyter cell.
# Needs: pandas numpy scikit-learn soundfile scipy matplotlib
# Outputs go to artifacts/eda/ (add `artifacts/` to .gitignore).

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path("data/vishguard")
ASLC = Path("data/arabic_scam")
OUT = Path("artifacts/eda")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(json.loads((ROOT / "annotations_with_audio.json").read_text(encoding="utf-8")))
splits = json.loads(Path("src/data/splits.json").read_text(encoding="utf-8"))
split_of = {i: s for s in ("train", "val", "test") for i in splits[s]}
df["split"] = df["id"].map(split_of)
df["y"] = (df["type"] == "fraudulent").astype(int)
df["lot"] = df["id"].str.split("_").str[0]
df["n_words"] = df["script"].str.split().str.len()
df["n_chars"] = df["script"].str.len()
df["wav"] = df["id"].apply(lambda i: ROOT / "audio" / f"{i}.wav")
print(df.shape, "| missing wav:", (~df["wav"].apply(Path.exists)).sum(), "| no split:", df["split"].isna().sum())

# %% [markdown]
# ## 1. Labels, splits, lots

# %%
print(pd.crosstab([df.language, df.type], df.split, margins=True))
print()
print("Fraud rate per lot (a lot that is all-fraud or all-legit is a possible shortcut):")
print(df.groupby("lot").agg(n=("id", "size"), fraud_rate=("y", "mean"),
                            langs=("language", lambda s: ",".join(sorted(set(s))))))

# %% [markdown]
# ## 2. Text: length, duplicates, discriminative n-grams

# %%
print(df.groupby(["language", "type"])[["n_words", "n_chars"]].describe().round(1).T)
print()
print("Share of scripts that have an exact duplicate, by label:")
print(df.groupby("type")["script"].apply(lambda s: s.duplicated(keep=False).mean()).round(3))

# %%
rows = []
for lang, d in df.groupby("language"):
    tr, te = d[d.split == "train"], d[d.split == "test"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr.script), vec.transform(te.script)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, tr.y)
    auc = roc_auc_score(te.y, clf.predict_proba(Xte)[:, 1])
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print(f"[{lang}] text-only test AUC={auc:.3f}")
    print("   fraud  :", list(names[order[-8:]][::-1]))
    print("   legit  :", list(names[order[:8]]))
    rows.append((lang, auc))

# %% [markdown]
# ## 3. Audio: metadata + loudness / silence / high-frequency energy (cached)

# %%
def audio_stats(path, max_s=40):
    info = sf.info(str(path))
    x, sr = sf.read(str(path), dtype="float32", always_2d=True, frames=int(max_s * info.samplerate))
    x = x.mean(axis=1)
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    hop = max(int(0.025 * sr), 1)
    n = len(x) // hop
    fr = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12) if n else np.array([rms])
    db = 20 * np.log10(fr / (fr.max() + 1e-12) + 1e-12)
    f, p = welch(x, sr, nperseg=2048)
    hf = p[f >= 4000].sum() / (p.sum() + 1e-12) if sr > 8000 else np.nan
    return dict(sr=sr, channels=info.channels, dur=len(x) / sr, rms_db=20 * np.log10(rms),
                peak=float(np.abs(x).max()), silence_frac=float((db < -35).mean()), hf_ratio=float(hf))


def stats_table(paths, cache):
    if cache.exists():
        return pd.read_csv(cache)
    t = pd.DataFrame([audio_stats(p) for p in paths])
    t.to_csv(cache, index=False)
    return t


st = stats_table(df["wav"], OUT / "vishguard_audio_stats.csv")  # takes a few minutes the first time
df = pd.concat([df.reset_index(drop=True), st], axis=1)
print(df.groupby("type")[["dur", "rms_db", "peak", "silence_frac", "hf_ratio"]].describe().round(3).T)
print()
print("Sampling rate x channels:")
print(pd.crosstab([df.sr, df.channels], df.type))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for t, c in (("fraudulent", "tab:red"), ("legitimate", "tab:green")):
    d = df[df.type == t]
    ax[0].hist(d.dur, bins=30, alpha=.5, label=t, color=c)
    ax[1].hist(d.rms_db, bins=30, alpha=.5, label=t, color=c)
    ax[2].hist(d.hf_ratio.dropna(), bins=30, alpha=.5, label=t, color=c)
ax[0].set_title("duration (s)"); ax[1].set_title("RMS (dBFS)"); ax[2].set_title("energy ratio above 4 kHz")
ax[0].legend()
plt.tight_layout(); plt.savefig(OUT / "audio_distributions.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. Shortcut checks
# One weak feature at a time, trained on `train`, scored on `test`. An AUC well above 0.5 for a
# feature that has nothing to do with scams (duration, sampling rate, lot, loudness...) means a
# model can cheat, and every later result needs that caveat.

# %%
def single_feature(d, col):
    tr, te = d[d.split == "train"], d[d.split == "test"]
    m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
    m.fit(tr[[col]].fillna(0), tr.y)
    p = m.predict_proba(te[[col]].fillna(0))[:, 1]
    return roc_auc_score(te.y, p), accuracy_score(te.y, p > 0.5)


feats = ["dur", "n_words", "n_chars", "sr", "channels", "rms_db", "peak", "silence_frac", "hf_ratio"]
res = []
for scope, d in [("all", df)] + [(l, g) for l, g in df.groupby("language")]:
    for f in feats:
        auc, acc = single_feature(d, f)
        res.append(dict(scope=scope, feature=f, auc=round(auc, 3), acc=round(acc, 3)))
res = pd.DataFrame(res)

# lot as a categorical feature
tr, te = df[df.split == "train"], df[df.split == "test"]
Xtr = pd.get_dummies(tr["lot"]); Xte = pd.get_dummies(te["lot"]).reindex(columns=Xtr.columns, fill_value=0)
lot_auc = roc_auc_score(te.y, LogisticRegression(max_iter=1000).fit(Xtr, tr.y).predict_proba(Xte)[:, 1])
res = pd.concat([res, pd.DataFrame([dict(scope="all", feature="lot (one-hot)", auc=round(lot_auc, 3), acc=np.nan)])])
print(res.pivot(index="feature", columns="scope", values="auc"))
print("\nSuspicious (AUC >= 0.6 or <= 0.4):")
print(res[(res.auc >= 0.6) | (res.auc <= 0.4)].sort_values("auc", ascending=False))

# %% [markdown]
# ## 5. Annotations: how labels co-occur

# %%
from collections import Counter

def count(col, d):
    return Counter(v for lst in d[col] for v in (lst or []))

for t, d in df.groupby("type"):
    print(f"--- {t}")
    for col in ("persuasion_patterns", "emotion", "tone", "behavior"):
        print(f"{col}:", dict(count(col, d).most_common(8)))

# %% [markdown]
# ## 6. ASLC-448 (real speech): dialects, labels, audio properties vs VISHGUARD

# %%
meta = pd.read_csv(ASLC / "audio" / "audio_metadata.csv")
print(meta.columns.tolist())
print(meta.groupby(["label", "dialect"]).size().unstack(fill_value=0))
print(meta.groupby("label")["duration_sec"].describe().round(1))

files = {p.name: p for p in (ASLC / "audio").rglob("*.wav")}
meta["wav"] = meta["audio_path"].apply(lambda p: files.get(Path(p).name))
print("unresolved wav paths:", meta["wav"].isna().sum())
ok = meta.dropna(subset=["wav"]).reset_index(drop=True)
ast = stats_table(ok["wav"], OUT / "aslc_audio_stats.csv")
ok = pd.concat([ok, ast], axis=1)
print(ok.groupby("label")[["sr", "dur", "rms_db", "silence_frac", "hf_ratio"]].mean().round(3))

# %%
cmp = pd.concat([df.assign(corpus="VISHGUARD (synthetic)"), ok.assign(corpus="ASLC-448 (real)")])
print(cmp.groupby("corpus")[["dur", "rms_db", "silence_frac", "hf_ratio"]].describe().round(3).T)