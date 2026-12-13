"""Tests de robustesse construits à partir de VISHGUARD uniquement (aucune donnée externe).

Le test officiel est presque parfait (F1 ≈ 1,00) : il ne permet plus de départager les modèles.
On crée donc des versions « plus difficiles » des mêmes appels de test, pour mesurer si un modèle
comprend le contenu ou s'il s'appuie sur des formules de style :

- normal          : les 26 premiers mots (comme partout dans le projet) ;
- sans_ouverture  : on retire la première phrase (« Bonjour, … », « Attention ! … », « Je suis … »),
                    puis on garde les 26 mots suivants → il faut reconnaître la demande, la menace… ;
- bruit           : simulation d'une transcription automatique imparfaite (minuscules, sans ponctuation,
                    ~10 % de mots avec une faute de lettre, ~5 % de mots oubliés) ;
- sans_ouverture+bruit : les deux à la fois (le cas le plus difficile).

Les modèles sont toujours entraînés et réglés (seuil) sur la version normale de train/validation ;
seules les versions de test changent.
"""
import random
import re

from common import first_words

N_WORDS = 26
SENT = re.compile(r"(?<=[.!?؟])\s+")
PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)


def sans_ouverture(text: str) -> str:
    """Retire la première phrase (tous les textes en ont au moins 3)."""
    parts = SENT.split(text, maxsplit=1)
    return parts[1] if len(parts) > 1 else text


def bruit(text: str, seed: int, p_typo=0.10, p_drop=0.05) -> str:
    """Erreurs typiques de reconnaissance vocale, reproductibles (graine = n° de l'appel)."""
    rng = random.Random(seed)
    words = PUNCT.sub(" ", text.lower()).split()
    out = []
    for w in words:
        r = rng.random()
        if r < p_drop:
            continue                                   # mot oublié
        if r < p_drop + p_typo and len(w) > 2:
            i = rng.randrange(len(w))
            op = rng.choice(["sub", "del", "dup"])
            c = rng.choice(w)                          # lettre de la même langue / alphabet
            w = w[:i] + (c if op == "sub" else w[i] * 2 if op == "dup" else "") + w[i + 1:]
        out.append(w)
    return " ".join(out)


VARIANTS = {
    "normal": lambda t, s: t,
    "sans_ouverture": lambda t, s: sans_ouverture(t),
    "bruit": lambda t, s: bruit(t, s),
    "sans_ouverture+bruit": lambda t, s: bruit(sans_ouverture(t), s),
}


def variant_texts(vg, name: str, n=N_WORDS) -> list[str]:
    """Textes de tout le corpus dans une version donnée, tronqués aux n premiers mots."""
    f = VARIANTS[name]
    return [first_words(f(t, k), n) for k, t in enumerate(vg.text)]
