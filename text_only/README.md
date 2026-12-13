# VISHGUARD – partie « Text Only »

Classer un appel en **vishing / légitime** à partir de sa **transcription uniquement**,
en utilisant **uniquement le dataset VISHGUARD**. Mêmes découpages et même protocole que la partie
audio (`audio_only/`), pour que les deux soient comparables puis fusionnables.

Document détaillé (étapes A → Z, choix, problèmes, résultats) : `Text_Only_VISHGUARD.docx`.

## Pipeline

| Script | Rôle |
|---|---|
| `common.py` | chargement des transcriptions VISHGUARD, nettoyage des espaces, découpages identiques à l'audio |
| `evaluate.py` | protocole commun : split_random et split_lot, seuil choisi sur la validation, F1 / AUC / F1 par langue |
| `run_tfidf.py` | contrôle « longueur seule » + TF-IDF caractères (baseline officielle) + TF-IDF mots |
| `run_embeddings.py [modèle]` | encodeur multilingue (`multilingual-e5-small` par défaut) + régression logistique |
| `evaluate_dataset.py` | **évaluation officielle** 70/15/15 avec matrice de confusion et liste des erreurs |
| `cross_lingual.py` | entraîné sur 2 langues, testé sur la 3ᵉ |
| `make_figures.py` | figures (`outputs/figures/`) |
| `predict_text.py` | tester une phrase, un fichier `.txt` ou un dossier |

```powershell
cd C:\Users\asus\Documents\m.projet\text_only
python run_tfidf.py
python run_embeddings.py
python evaluate_dataset.py
python cross_lingual.py
python make_figures.py
python predict_text.py "Bonjour, je suis l'agent de votre banque, votre compte est bloqué"
```

## Le raccourci « longueur », côté texte

Comme pour l'audio (durée), **les scripts frauduleux sont plus longs** : 60 mots contre 41 (médianes).
Le nombre de mots seul donne **AUC 0,96** sur VISHGUARD. Chaque modèle est donc aussi évalué sur les
**26 premiers mots**, ce qui correspond à 10 s de parole au débit médian du corpus : c'est l'équivalent
exact de la fenêtre de 10 s de l'audio. Sur cette fenêtre, la longueur ne donne plus rien (AUC 0,52).

## Résultat officiel (`evaluate_dataset.py`, 459 appels de test, 26 premiers mots)

| Modèle | Accuracy | F1 macro | AUC | Erreurs |
|---|---|---|---|---|
| **TF-IDF caractères** | 1,000 | 1,000 | 1,000 | 0 / 459 |
| **multilingual-e5-small** | 0,996 | 0,996 | 1,000 | 2 / 459 (2 appels légitimes français) |

## Tous les modèles (26 premiers mots, test, F1 · AUC)

| Modèle | Découpage aléatoire | Découpage par lot |
|---|---|---|
| Longueur seule (contrôle) | 0,52 · 0,52 | 0,55 · 0,55 |
| **TF-IDF caractères** (baseline) | **1,000 · 1,00** | **0,997 · 1,00** |
| TF-IDF mots | 0,993 · 1,00 | 0,995 · 1,00 |
| **multilingual-e5-small** | **0,996 · 1,00** | **0,990 · 1,00** |

Détails : `outputs/results_*.csv`.

### Transfert entre langues (`cross_lingual.py`, 26 premiers mots, AUC)

| Langue de test (jamais vue) | TF-IDF caractères | TF-IDF mots | multilingual-e5 |
|---|---|---|---|
| Anglais (train fr + ar) | 0,98 | 0,97 | 1,00 |
| Français (train en + ar) | 0,98 | 0,95 | 1,00 |
| **Arabe (train en + fr)** | **0,68** | **0,70** | **1,00** |

TF-IDF transfère entre anglais et français (même alphabet, beaucoup de mots communs) mais pas
vers l'arabe ; l'encodeur multilingue place les trois langues dans le même espace et transfère parfaitement.

## Mots les plus indicatifs (`outputs/top_words.csv`)

- Vishing : *je suis, I am, أنا, urgent, agent, attention, félicitations, يجب (il faut), security, reward, officer, federal*
- Légitime : *ceci est un message, this is, مرحبا (bonjour), نتصل بك (nous vous appelons), please, veuillez, notification, bonjour*

Les fraudeurs se présentent (« je suis l'agent… »), pressent et menacent ; les appels légitimes
sont des messages informatifs et polis. Une partie de ces indices reflète aussi le **style de génération**
des scripts : en français, 147 appels légitimes commencent par « Bonjour » contre 7 appels de vishing.

## Conclusions

1. **Dans VISHGUARD, le texte est presque parfaitement séparable** (F1 1,00 / 0,996 sur 26 mots) :
   les scripts synthétiques utilisent un vocabulaire très typé par classe.
2. **Diversité linguistique** : un encodeur multilingue est nécessaire pour transférer vers une langue
   d'un autre alphabet (arabe : 1,00 contre 0,68 pour TF-IDF).
3. Pour la fusion : comme le texte atteint déjà ~1,00 sur VISHGUARD, la fusion ne pourra pas l'améliorer
   *dans* ce corpus ; son intérêt est d'apporter le ton (audio) quand les mots sont ambigus.

## Deep Learning avancé (entraînement sur GPU Kaggle)

Kaggle sert **uniquement à l'entraînement** ; le projet et le dataset restent sur le PC.

| Fichier | Rôle |
|---|---|
| `robustness.py` | versions plus difficiles des appels, construites à partir de VISHGUARD : sans la 1ʳᵉ phrase, fautes de transcription simulées, les deux |
| `run_frozen.py` | encodeurs e5 small / base / large gelés + régression logistique (sur le PC) |
| `run_finetune.py` | fine-tuning complet d'un Transformer (XLM-RoBERTa…), option `--augment`, `--save` |
| `kaggle/` | `vishguard_texte_kaggle.zip` (code + transcriptions, sans audio) et le notebook `VISHGUARD_texte_kaggle.ipynb` |
| `predict_finetuned.py` | utiliser sur le PC le checkpoint récupéré de Kaggle ; `--verifier` recalcule le test et compare à Kaggle |
| `compare_models.py` | comparaison finale : classement sur les 4 versions de la **validation**, test rapporté ensuite |
| `test_phrases.py` | contrôle de bon sens sur 12 phrases écrites par l'équipe (8 vishing, 4 légitimes, 3 langues) |

Même découpage partout (vérifié par empreinte dans le notebook) ; le test n'est jamais utilisé pour
l'entraînement ni le réglage : époque retenue et seuil choisis sur la validation.

```powershell
python compare_models.py
python test_phrases.py
python predict_finetuned.py --verifier
```

### Résultats (F1 macro, découpage aléatoire officiel)

Versions : normal / sans 1ʳᵉ phrase / fautes / les deux.

| Modèle | Validation (sert à classer) | Test (rapporté) | Phrases de l'équipe (vishing détectés) |
|---|---|---|---|
| TF-IDF caractères | 0,998 / 0,974 / 0,996 / 0,976 | 1,000 / 0,989 / 1,000 / 0,989 | 5 / 8 |
| e5-small gelé | 0,996 / 0,974 / 0,987 / 0,967 | 0,996 / 0,983 / 0,996 / 0,974 | **8 / 8** |
| e5-base gelé | 0,996 / 0,976 / 0,996 / 0,976 | 1,000 / 0,987 / 0,996 / 0,980 | – |
| e5-large gelé | 0,998 / 0,989 / 0,996 / 0,985 | 0,996 / 0,991 / 0,996 / 0,996 | – |
| XLM-R fine-tuné | 0,998 / 0,991 / 0,998 / 0,987 | 0,996 / 0,991 / 0,998 / 0,985 | 3 / 8 |
| **XLM-R fine-tuné + augmentation** | **0,996 / 0,991 / 0,996 / 0,991** | **0,998 / 0,993 / 0,998 / 0,991** | 3 / 8 |
| Modèle final (moyenne TF-IDF + e5) | – | – | 6 / 8 |

Les 4 phrases légitimes sont bien classées par tous les modèles.
Figure : `outputs/figures/texte_comparaison_modeles.png` ; détails : `outputs/comparaison_finale.csv`,
`outputs/results_validation_robustesse.csv`, `outputs/test_phrases_equipe.csv`.

### Décision : le modèle final reste TF-IDF + multilingual-e5-small

- Sur VISHGUARD, XLM-R fine-tuné + augmentation est le **meilleur sur la validation**, surtout sur les
  versions difficiles (0,991 contre 0,976 pour TF-IDF sur « sans 1ʳᵉ phrase + fautes »).
- Mais sur nos propres phrases, il **rate 5 vishing sur 8**, surtout celles qui commencent par
  « Bonjour / Hello / مرحبا ». Dans VISHGUARD, ces salutations signalent presque toujours un appel légitime
  (en français : 147 légitimes contre 7 vishing) : le fine-tuning a **amplifié ce raccourci de style**,
  que la validation (mêmes scripts générés) ne peut pas révéler.
- Le modèle final reste donc TF-IDF + e5 (`predict_text.py`), et XLM-R est présenté comme une expérience.
  Piste : réentraîner XLM-R en ajoutant des salutations aux appels de vishing du train.
