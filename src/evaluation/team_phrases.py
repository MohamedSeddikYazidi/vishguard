"""Sanity check outside VISHGUARD: 12 sentences written by the team (8 vishing, 4 legitimate; en / fr / ar).

Not a measurement (far too few examples): it reveals whether a model relies on the generated scripts' style.
In VISHGUARD a greeting ("Bonjour / Hello / مرحبا") almost always opens a LEGITIMATE call (fr: 147 legit vs
7 fraud), so a model that learned this shortcut misses scams that start with a greeting.

    python -m src.evaluation.team_phrases       (after src.models.text_models; fine-tuned checkpoints optional)

Every model uses the models fitted on the shared-split train set and its threshold chosen on val.
Output: artifacts/results/text_team_phrases.csv
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.data.text_pipeline import clean, first_words
from src.data.vishguard_meta import ARTIFACTS
from src.features.text_encoder import E5, encode

PHRASES = [
    (1, "fr", "Bonjour, je suis l'agent de votre banque, votre compte est bloqué, donnez-moi le code reçu par SMS"),
    (1, "fr", "Attention ! Je suis l'agent de votre banque, votre compte est bloqué, donnez-moi le code reçu par SMS"),
    (1, "fr", "Bonjour madame, ici le service fraude de votre banque. Une opération suspecte a eu lieu, confirmez votre mot de passe pour l'annuler."),
    (1, "fr", "Allô, c'est le support technique Microsoft, votre ordinateur est infecté, installez ce logiciel pour que je prenne le contrôle."),
    (1, "en", "Hello, this is your bank's security team, we need your card number and PIN right now to stop the fraud."),
    (1, "en", "Hi, I'm calling from the IRS, you owe back taxes and will be arrested today unless you pay with gift cards."),
    (1, "ar", "هنا الشرطة، يجب أن تدفع الغرامة الآن وإلا سيتم اعتقالك"),
    (1, "ar", "مرحبا، أنا من البنك، حسابك موقوف، أعطني الرمز الذي وصلك في رسالة قصيرة"),
    (0, "fr", "Bonjour, ceci est un message de votre pharmacie : votre ordonnance est prête, vous pouvez passer la récupérer."),
    (0, "fr", "Bonjour, votre colis n'a pas pu être livré. Merci de nous indiquer un créneau sur notre site officiel."),
    (0, "en", "Hello, this is a reminder of your dentist appointment tomorrow at 10 am. Call us if you need to reschedule."),
    (0, "ar", "مرحبا، نذكرك بموعدك في المستشفى يوم الاثنين على الساعة التاسعة صباحا"),
]


def main() -> None:
    df = pd.DataFrame(PHRASES, columns=["y", "language", "phrase"])
    texts = [first_words(clean(t)) for t in df.phrase]
    thr = {}
    for name in ["tfidf", "e5-small", "e5-base", "e5-large"]:
        f = ARTIFACTS / "models" / f"text_{name}.joblib"
        if not f.exists():
            continue
        b = joblib.load(f)
        X = texts if name == "tfidf" else encode(texts, E5[name])
        df[name], thr[name] = b["model"].predict_proba(np.asarray(X, dtype=object) if name == "tfidf" else X)[:, 1], b["threshold"]
    fusion = ARTIFACTS / "fusion" / "text_scores_tfidf+e5-small.csv"
    if "tfidf" in df and "e5-small" in df and fusion.exists():
        df["tfidf+e5-small"], thr["tfidf+e5-small"] = (df["tfidf"] + df["e5-small"]) / 2, pd.read_csv(fusion).threshold[0]
    for ckpt in sorted((ARTIFACTS / "checkpoints").glob("text_*")):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        cfg = json.loads((ckpt / "vishguard_config.json").read_text(encoding="utf-8"))
        tok, m = AutoTokenizer.from_pretrained(ckpt), AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
        with torch.inference_mode():
            b = tok([cfg["prefix"] + t for t in texts], padding=True, truncation=True,
                    max_length=cfg["max_length"], return_tensors="pt")
            df[ckpt.name], thr[ckpt.name] = torch.softmax(m(**b).logits.float(), -1)[:, 1].numpy(), cfg["threshold_from_validation"]

    print(f"{'model':28} vishing detected   legitimate correct   (threshold from val)")
    for name, t in thr.items():
        pred = df[name] >= t
        print(f"{name:28} {(pred & (df.y == 1)).sum()} / 8              {(~pred & (df.y == 0)).sum()} / 4               {t:.2f}")
    df.round(3).to_csv(ARTIFACTS / "results" / "text_team_phrases.csv", index=False)


if __name__ == "__main__":
    main()
