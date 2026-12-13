"""Test qualitatif : 12 phrases écrites par l'équipe (8 vishing, 4 légitimes, 3 langues), hors VISHGUARD.

Ce n'est pas une mesure (trop peu d'exemples) : c'est un contrôle de bon sens qui révèle si un modèle
s'appuie sur le style des scripts générés (ex. « Bonjour / Hello / مرحبا » = légitime dans VISHGUARD).

Modèles comparés (chacun avec le seuil choisi sur la validation) :
  TF-IDF caractères, multilingual-e5-small gelé, modèle final (moyenne TF-IDF + e5 ≥ 0,5),
  XLM-RoBERTa fine-tuné sur Kaggle, avec et sans augmentation (si les checkpoints sont dans outputs/).

Usage : python test_phrases.py        Sortie : outputs/test_phrases_equipe.csv
"""
import sys

import joblib
import pandas as pd
from transformers import AutoModel, AutoTokenizer

from common import OUT, clean, first_words
from predict_text import MODEL_FILE, encode, train

sys.stdout.reconfigure(encoding="utf-8")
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
# seuils choisis sur la validation (evaluate_dataset.py) ; modèle final : moyenne ≥ 0,5
THR = {"TF-IDF": 0.45, "e5-small": 0.25, "final (TF-IDF+e5)": 0.5}

if __name__ == "__main__":
    df = pd.DataFrame(PHRASES, columns=["label", "langue", "phrase"])
    texts = [first_words(clean(t), 26) for t in df.phrase]
    b = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else train()
    tok, enc = AutoTokenizer.from_pretrained(b["encoder"]), AutoModel.from_pretrained(b["encoder"]).eval()
    df["TF-IDF"] = b["tfidf"].predict_proba(texts)[:, 1]
    df["e5-small"] = b["e5"].predict_proba(encode(texts, tok, enc))[:, 1]
    df["final (TF-IDF+e5)"] = (df["TF-IDF"] + df["e5-small"]) / 2
    for name, tag in [("XLM-R fine-tuné", "xlm-roberta-base"), ("XLM-R fine-tuné + augm.", "xlm-roberta-base_aug")]:
        ckpt = OUT / f"checkpoint_{tag}"
        if (ckpt / "model.safetensors").exists():
            from predict_finetuned import load, scores
            cfg, tk, m = load(ckpt)
            df[name], THR[name] = scores(texts, cfg, tk, m), cfg["threshold_from_validation"]

    print(f"{'modèle':26} vishing détectés   légitimes corrects")
    for name, thr in THR.items():
        pred = df[name] >= thr
        print(f"{name:26} {(pred & (df.label == 1)).sum()} / {(df.label == 1).sum()}             "
              f"{(~pred & (df.label == 0)).sum()} / {(df.label == 0).sum()}      (seuil {thr:.2f})")
    df.round(3).to_csv(OUT / "test_phrases_equipe.csv", index=False)
    print(f"\nOK -> {OUT / 'test_phrases_equipe.csv'}")
