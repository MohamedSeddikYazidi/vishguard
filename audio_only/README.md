# VISHGUARD – partie « Audio Only »

Classer un appel en **vishing / légitime** à partir du **son uniquement** (aucun texte),
en utilisant **uniquement le dataset VISHGUARD** et son découpage officiel train / validation / test.

Document détaillé (étapes A → Z, choix, problèmes, résultats) : `Audio_Only_VISHGUARD.docx`.

## Pipeline

| Script | Rôle |
|---|---|
| `common.py` | métadonnées, chargement audio (mono 16 kHz), découpages train/val/test |
| `extract_handcrafted.py [10]` | MFCC + deltas + spectre + prosodie (F0, pauses, débit, énergie). `10` = 10 premières secondes |
| `extract_wav2vec.py [modèle] [couche]` | représentations XLS-R (moyenne + écart-type d'une couche), 10 premières secondes |
| `train_eval.py <source>` | LogReg / Random Forest / XGBoost, seuil choisi sur la validation, F1 macro + AUC + F1 par langue, audit de fuite |
| `evaluate_dataset.py` | **évaluation officielle** : 70/15/15, seuil sur validation, mesure unique sur le test |
| `train_final.py` | modèle final XLS-R + LogReg sur les 3 059 appels VISHGUARD → `outputs/model_audio_xlsr.joblib` |
| `predict.py <wav ou dossier>` | score de vishing (0–1) et décision pour un fichier audio |

```powershell
python extract_handcrafted.py            # appel complet (montre le raccourci « durée »)
python train_eval.py handcrafted
python extract_handcrafted.py 10         # 10 premières secondes
python train_eval.py handcrafted_crop10
python extract_wav2vec.py facebook/wav2vec2-xls-r-300m 12
python train_eval.py wav2vec_crop10
python evaluate_dataset.py               # résultat officiel
python train_final.py
python predict.py ..\data\vishguard\audio\lot1_en_fraud_001.wav
```

Note : `extract_wav2vec.py` ne calcule que les 13 premières couches de XLS-R (seule la
couche 12 est utilisée) — représentations identiques, ~2× plus rapide. Sur batterie, le CPU est bridé :
brancher le PC pour les extractions longues (~3 s/appel sur secteur).

Deux protocoles d'évaluation :
- `split_random` : 70/15/15 stratifié langue × classe (protocole officiel du dataset) ;
- `split_lot` : des lots entiers sont réservés au test → scénarios jamais vus.

## Résultat officiel (`evaluate_dataset.py`, 459 appels de test)

| Accuracy | F1 macro | AUC | Erreurs |
|---|---|---|---|
| **0,987** | **0,987** | **0,9995** | 6 / 459 (5 vishing manqués, 1 fausse alerte) |

F1 par langue : arabe 0,993 · français 0,993 · anglais 0,975.

## Comparaison des caractéristiques (test, F1 · AUC)

| Caractéristiques | Appel complet | 10 premières s | 10 s, split par lot |
|---|---|---|---|
| Durée seule (contrôle) | 0,91 · 0,98 | – | – |
| MFCC (baseline officielle) | 0,86 · 0,93 | 0,80 · 0,89 | 0,81 · 0,91 |
| Prosodie seule | 0,99 · 1,00 | 0,77 · 0,87 | 0,78 · 0,88 |
| Tout | 1,00 · 1,00 | 0,96 · 0,99 | 0,97 · 0,99 |
| **Propre (sans artefacts)** | – | **0,88 · 0,95** | **0,88 · 0,96** |
| **XLS-R 300m, couche 12** (LogReg) | – | **0,99 · 1,00** | **0,995 · 1,00** |

XGBoost pour les caractéristiques classiques. Détails : `outputs/results_*.csv`, figures dans `outputs/figures/`.

## Points d'attention (corpus synthétique)

1. **Durée = raccourci.** Les appels frauduleux durent ~10 s de plus. La durée seule donne AUC 0,98.
   → On évalue sur une fenêtre fixe de 10 s.
2. **Moyennes des deltas MFCC = artefact.** Elles reflètent l'enveloppe du mixage, pas la parole.
   Les retirer coûte ~7 points de F1 (ensemble « propre »).
3. **Format d'origine (24/44,1/48 kHz, mono/stéréo)** : vérifié, ne prédit pas la classe (AUC 0,50).
4. Toutes les voix sont synthétiques : les résultats valent pour VISHGUARD ; la transposition à de
   vrais appels n'est pas mesurée dans ce projet.

## Conclusion

- XLS-R (F1 0,99) > caractéristiques propres (0,88) > MFCC seul (0,80) > prosodie seule (0,77).
- Même performance sur des lots jamais vus et dans les trois langues (anglais, français, arabe).
- La prosodie seule aide (0,77) mais ne suffit pas ; les représentations pré-entraînées sont nettement supérieures.
