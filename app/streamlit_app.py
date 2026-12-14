"""VishGuard - presentation and demo interface.

Run from the repo root:
    pip install streamlit
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
os.chdir(ROOT)

import team_models  # noqa: E402

SR = 16_000
st.set_page_config(page_title="VishGuard", page_icon="📞", layout="wide")


# ======================================================================= helpers
def read_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def show_image(path, caption):
    if Path(path).exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"(figure not found: {path})")


@st.cache_resource(show_spinner="Loading XLS-R (first time only)...")
def load_encoder():
    import torch
    from transformers import Wav2Vec2Model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device).eval()
    return enc, device


@st.cache_resource(show_spinner="Loading audio models...")
def load_audio_models(name="crop8"):
    import joblib
    import torch

    from src.models.train_audio_models import build_wmlp

    _, device = load_encoder()
    mdir = Path("models/audio") / name
    if not mdir.exists():
        return None
    cfg = json.loads((mdir / "config.json").read_text())
    out = {"cfg": cfg, "lr": joblib.load(mdir / f"lr_L{cfg['layer']}.joblib"), "mlps": []}
    res = read_json(f"artifacts/audio_models_{name}.json") or {"models": {}}
    out["thr_mlp"] = res["models"].get("p_wmlp", {}).get("threshold_from_vg_val", 0.5)
    if (mdir / "wmlp_norm.npz").exists():
        nz = np.load(mdir / "wmlp_norm.npz")
        out["mu"], out["sd"] = torch.tensor(nz["mu"], device=device), torch.tensor(nz["sd"], device=device)
        L, D = nz["mu"].shape
        for p in sorted(mdir.glob("wmlp_seed*.pt")):
            m = build_wmlp(L, D).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            m.eval()
            out["mlps"].append(m)
    return out


@st.cache_resource(show_spinner="Loading streaming model...")
def load_streaming():
    import torch

    from src.models.train_streaming import build_gru

    _, device = load_encoder()
    mdir = Path("models/audio/streaming")
    if not (mdir / "config.json").exists():
        return None
    cfg = json.loads((mdir / "config.json").read_text())
    nz = np.load(mdir / "norm.npz")
    models = []
    for p in sorted(mdir.glob("gru_seed*.pt")):
        m = build_gru(cfg["d_in"]).to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
        models.append(m)
    return {"cfg": cfg, "models": models,
            "mu": torch.tensor(nz["mu"], device=device), "sd": torch.tensor(nz["sd"], device=device)}


@st.cache_resource(show_spinner="Loading team models...")
def load_team():
    out = {}
    for key, fn in (("text", team_models.load_text_model), ("fusion", team_models.load_fusion_model)):
        try:
            out[key] = fn()
        except Exception as e:                                      # a broken teammate model must not kill the demo
            out[key] = None
            out[f"{key}_error"] = repr(e)
    return out


def trimmed_audio(path, top_db=30):
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    iv = librosa.effects.split(y, top_db=top_db)
    return (np.concatenate([y[s:e] for s, e in iv]) if len(iv) else y).astype(np.float32), len(y) / SR


def encode(x: np.ndarray):
    """Normalised waveform(s) (B, n) -> hidden states tuple."""
    import torch

    enc, device = load_encoder()
    t = torch.from_numpy(np.atleast_2d(x)).to(device)
    t = (t - t.mean(1, keepdim=True)) / (t.std(1, keepdim=True) + 1e-7)
    with torch.inference_mode():
        return enc(t, output_hidden_states=True).hidden_states


def audio_scores(y_trim, am):
    """Whole-call score with the length-controlled models (8 s centre window)."""
    import torch

    L = int(am["cfg"].get("crop_sec", 8) * SR) or len(y_trim)
    w = np.tile(y_trim, int(np.ceil(L / max(len(y_trim), 1))))[:L] if len(y_trim) < L else y_trim
    s = (len(w) - L) // 2
    hs = torch.stack(encode(w[s:s + L]))[:, 0].float()                 # (layers, T, 1024)
    v = torch.cat([hs.mean(1), hs.std(1, unbiased=False)], -1)          # (layers, 2048)
    feat = v.cpu().numpy()
    out = {"p_lr": float(am["lr"]["model"].predict_proba(feat[am["cfg"]["layer"]][None])[0, 1]),
           "thr_lr": float(am["lr"]["threshold"]), "audio_vec": feat[am["cfg"]["layer"]]}
    if am["mlps"]:
        with torch.no_grad():
            x = (v[None] - am["mu"]) / am["sd"]
            out["p_wmlp"] = float(np.mean([torch.sigmoid(m(x)).item() for m in am["mlps"]]))
        out["thr_wmlp"] = am["thr_mlp"]
    return out


def streaming_scores(y_trim, sm):
    import torch

    T = sm["cfg"]["max_sec"]
    n = min(len(y_trim) // SR, T)
    if n == 0:
        return []
    chunks = y_trim[: n * SR].reshape(n, SR)
    hs = encode(chunks)
    feats = torch.stack([hs[l].mean(1) for l in sm["cfg"]["layers"]], 1).float().reshape(n, -1)
    states, probs = [None] * len(sm["models"]), []
    with torch.no_grad():
        for t in range(n):
            x = (feats[t] - sm["mu"]) / sm["sd"]
            ps = []
            for k, m in enumerate(sm["models"]):
                logit, states[k] = m(x[None, None], states[k])
                ps.append(torch.sigmoid(logit).item())
            probs.append(float(np.mean(ps)))
    return probs


@st.cache_data
def sample_calls():
    ann_p, sp_p = Path("data/vishguard/annotations_with_audio.json"), Path("src/data/splits.json")
    if not ann_p.exists() or not sp_p.exists():
        return pd.DataFrame()
    ann = pd.DataFrame(json.loads(ann_p.read_text(encoding="utf-8")))
    test = set(map(str, json.loads(sp_p.read_text(encoding="utf-8"))["test"]))
    ann = ann[ann["id"].astype(str).isin(test)].copy()
    ann["wav"] = [str(Path("data/vishguard/audio") / f"{i}.wav") for i in ann["id"]]
    ann["label"] = np.where(ann["type"] == "fraudulent", "fraud", "legit")
    return ann[["id", "language", "label", "script", "wav"]].reset_index(drop=True)


def verdict(p, thr):
    return ("🔴 fraud" if p >= thr else "🟢 legit") + f"  (p = {p:.2f})"


# ======================================================================= pages
def page_project():
    st.title("📞 VishGuard — detecting voice phishing (vishing)")
    st.markdown(
        "**Vishing** = voice + phishing: a phone call that manipulates someone into giving money or "
        "confidential information. VishGuard tries to tell a fraudulent call from a legitimate one using "
        "**what is said** (text), **how it sounds** (audio) and **how the voice behaves** (prosody), then "
        "combines them.")
    c1, c2, c3 = st.columns(3)
    c1.metric("VishGuard calls", "3,059", "EN / FR / AR, synthetic voices")
    c2.metric("ASLC-448 calls", "422", "8 Arabic dialects, AI voices")
    c3.metric("Team", "4 members", "text · audio · prosody · fusion")

    st.subheader("Pipeline")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f3f4f6", fontname="Helvetica"];
  call [label="Phone call\\n(WAV)", fillcolor="#dbeafe"];
  asr [label="Transcript"];
  text [label="Text model\\n(TF-IDF, XLM-R)"];
  audio [label="Audio model\\n(XLS-R + classifier)"];
  stream [label="Streaming audio\\n(second by second)"];
  prosody [label="Prosody\\n(eGeMAPS)"];
  fusion [label="Fusion model", fillcolor="#fde68a"];
  out [label="Fraud / legit\\n+ probability", fillcolor="#dcfce7"];
  call -> asr -> text -> fusion; call -> audio -> fusion; call -> prosody -> fusion;
  call -> stream; fusion -> out;
}""")
    st.subheader("Who did what")
    st.table(pd.DataFrame({
        "Member": ["1", "2", "3", "4"],
        "Part": ["Text & NLP", "Audio & speech AI", "Prosody & emotion", "Fusion & MLOps"],
        "Main work": ["TF-IDF baseline, XLM-R fine-tuning", "XLS-R features, bias audit, audio models, streaming",
                      "openSMILE / eGeMAPS features", "Multimodal fusion, integration, tracking"]}))


def page_findings():
    st.title("🔎 What we found")
    st.info("**Main finding:** on these datasets, a model can look almost perfect while learning the wrong thing. "
            "Fraud calls are simply **longer** — call length alone gives **0.977 AUC** on VishGuard.")

    st.subheader("1. Length is a shortcut")
    st.table(pd.DataFrame({
        "": ["Fraud calls (mean)", "Legit calls (mean)", "Length alone — AUC"],
        "VishGuard": ["26.5 s · 60 words", "16.9 s · 41 words", "0.977 (duration) · 0.945 (word count)"],
        "ASLC": ["30.7 s · 48 words", "23.1 s · 34 words", "0.739 (duration)"]}))
    st.caption("In the VishGuard test set, the shortest quarter of calls is 100% legit and the longest quarter 100% fraud.")

    st.subheader("2. Audio model results")
    rows = []
    for name, label in (("full", "Full calls"), ("crop8", "8 s centre window"), ("start", "8 s call opening")):
        r = read_json(f"artifacts/audio_models_{name}.json")
        if not r:
            continue
        for key, mlabel in (("p_duration", "Duration only"), ("p_lr", "XLS-R + logistic regression"),
                            ("p_wmlp", "XLS-R + layer-weighted MLP")):
            m = r["models"].get(key)
            if not m or (key == "p_duration" and name != "full"):
                continue
            rows.append({"Input": "—" if key == "p_duration" else label, "Model": mlabel,
                         "VishGuard test AUC": m["vg_test"]["auc"],
                         "ASLC test AUC": m["aslc_test"]["auc"],
                         "ASLC 95% CI": str(m["aslc_test"]["auc_ci95"])})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("(run src.models.train_audio_models to fill this table)")
    st.markdown("- With **full calls**, the audio model only **ties** with duration alone on ASLC.\n"
                "- With a **fixed 8 s window** (length removed), ASLC drops to **chance (~0.5)**.\n"
                "- VishGuard stays near **1.0** in every case: the synthetic voices are easy to tell apart.")
    show_image("artifacts/ssl_layer_sweep_xlsr_trim1_norm1_crop8x1.png", "ASLC transfer by XLS-R layer, 8 s window")

    st.subheader("3. Second-by-second detection")
    s = read_json("artifacts/streaming_results.json")
    show_image("artifacts/streaming_auc_by_second.png", "AUC by seconds heard (only calls still running are scored)")
    if s and s.get("checkpoints_aslc_test"):
        st.dataframe(pd.DataFrame([{"after": k, "GRU AUC": v["gru_auc"], "GRU 95% CI": str(v["gru_ci95"]),
                                    "running mean + LR AUC": v["cummean_lr_auc"]}
                                   for k, v in s["checkpoints_aslc_test"].items()]),
                     use_container_width=True, hide_index=True)

    st.subheader("4. Both datasets are synthetic")
    st.warning("VishGuard uses text-to-speech voices and ASLC uses AI-generated voices. "
               "No result here has been tested on **real phone calls** yet.")


def page_demo():
    st.title("🎧 Demo")
    am, sm, team = None, None, load_team()
    calls = sample_calls()
    src = st.radio("Call to analyse", ["Sample from the VishGuard test set", "Upload a WAV file"], horizontal=True)
    wav, transcript, language, true_label = None, "", "en", None
    if src.startswith("Sample"):
        if calls.empty:
            st.error("data/vishguard not found — run the app from the repo root.")
            return
        c1, c2 = st.columns(2)
        lang = c1.selectbox("Language", sorted(calls["language"].unique()))
        lab = c2.selectbox("True class", ["fraud", "legit"])
        sub = calls[(calls["language"] == lang) & (calls["label"] == lab)]
        if sub.empty:
            st.warning("No test call with this language and class.")
            return
        cid = st.selectbox("Call", sub["id"].tolist())
        row = sub[sub["id"] == cid].iloc[0]
        wav, transcript, language, true_label = row["wav"], row["script"], lang, lab
    else:
        up = st.file_uploader("WAV file", type=["wav"])
        language = st.selectbox("Language", ["ar", "en", "fr"])
        transcript = st.text_area("Transcript (optional, for the text model)")
        if up:
            tmp = Path(tempfile.gettempdir()) / f"vishguard_{up.name}"
            tmp.write_bytes(up.getvalue())
            wav = str(tmp)
    if not wav:
        return
    if Path(wav).exists():
        st.audio(wav)
    if transcript:
        with st.expander("Transcript"):
            st.write(transcript)

    if not st.button("Analyse the call", type="primary"):
        return
    am, sm = load_audio_models("crop8"), load_streaming()
    y_trim, total = trimmed_audio(wav)
    st.caption(f"Call length: {total:.1f} s ({len(y_trim) / SR:.1f} s of speech). "
               "Reminder: on these datasets, length alone predicts the class — the audio models below cannot see it.")

    c1, c2, c3, c4 = st.columns(4)
    p_audio = None
    if am:
        sc = audio_scores(y_trim, am)
        p_audio = sc.get("p_wmlp", sc["p_lr"])
        c1.metric("Audio (LR)", verdict(sc["p_lr"], sc["thr_lr"]))
        if "p_wmlp" in sc:
            c2.metric("Audio (MLP)", verdict(sc["p_wmlp"], sc["thr_wmlp"]))
    else:
        c1.warning("audio models not found (models/audio/crop8)")
    p_text = None
    if team.get("text") is not None and transcript:
        p_text = team_models.predict_text(team["text"], transcript, language)
    c3.metric("Text", verdict(p_text, 0.5) if p_text is not None else "not connected yet")
    p_fus = None
    if team.get("fusion") is not None:
        p_fus = team_models.predict_fusion(team["fusion"], p_text, p_audio,
                                           audio_vec=sc["audio_vec"] if am else None, transcript=transcript)
    c4.metric("Fusion", verdict(p_fus, 0.5) if p_fus is not None else "not connected yet")
    if true_label:
        st.caption(f"True class: **{true_label}**")
    for k in ("text_error", "fusion_error"):
        if team.get(k):
            st.error(f"{k.split('_')[0]} model failed to load: {team[k]}")

    if sm:
        probs = streaming_scores(y_trim, sm)
        if probs:
            st.subheader("Second by second")
            st.line_chart(pd.DataFrame({"fraud probability": probs}, index=pd.Index(range(1, len(probs) + 1),
                                                                                       name="seconds heard")))
            first = next((i + 1 for i, p in enumerate(probs) if p >= 0.8), None)
            st.write(f"Alert (p ≥ 0.8) after **{first} s**." if first else "No alert (p never reached 0.8).")
    st.caption("All models were trained on synthetic calls; scores on real phone calls are not validated.")


def page_next():
    st.title("🧭 What comes next")
    st.markdown("""
1. **A real-voice test set** — the same scripts read by real people, fraud and legit **matched in length**,
   each reader recording both classes. It is the only way to test the audio branch on human speech.
2. **Length-controlled evaluation for every model** — every text, audio and fusion result is reported next to a
   duration / word-count baseline, plus leave-one-language-out.
3. **Fusion that cannot cheat** — fusion uses the length-controlled audio, and is compared to text-only.
4. **Robustness** — telephone band-pass filtering, codec and noise augmentation, once real speech is available.
5. **Streaming deployment** — the second-by-second model is the starting point for a live call-warning system.
""")


PAGES = {"The project": page_project, "What we found": page_findings, "Demo": page_demo, "Next steps": page_next}
choice = st.sidebar.radio("VishGuard", list(PAGES))
st.sidebar.caption("TEK-UP · VishGuard team")
PAGES[choice]()