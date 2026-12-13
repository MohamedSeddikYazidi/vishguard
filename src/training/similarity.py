"""Transcript similarity audit on the frozen development cohort."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.splits import canonical, digest, normalized

THRESHOLDS = (0.90, 0.85, 0.80, 0.75)
GROUP_PROTOCOL = "split-v2-train-val-char-3-5-cosine-0.85-v1"


def char_vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float64)


def development_similarity(samples):
    """Fit description-only IDF to train and validation, as in the pilot audit."""
    rows = samples["train"] + samples["val"]
    vectors = char_vectorizer().fit_transform(normalized(row["text"]) for row in rows)
    return rows, (vectors @ vectors.T).tocsr()


def components(similarity, threshold):
    edges = similarity.copy()
    edges.data[edges.data + 1e-12 < threshold] = 0
    edges.eliminate_zeros()
    return connected_components(edges, directed=False)[1]


def prediction_groups(samples):
    rows, similarity = development_similarity(samples)
    groups = {}
    for row, group in zip(rows, components(similarity, 0.85), strict=True):
        groups.setdefault(group, []).append(row["id"])
    output = {}
    for members in groups.values():
        group_id = digest(canonical([GROUP_PROTOCOL, sorted(members)]))
        output.update(dict.fromkeys(members, group_id))
    return output


def similarity_report(samples):
    rows, similarity = development_similarity(samples)
    cut = len(samples["train"])
    cross = similarity[:cut, cut:].toarray()
    labels = np.array([row["label"] for row in rows])
    languages = np.array([row["language"] for row in rows])
    matches = {}
    for threshold in THRESHOLDS:
        left, right = np.where(cross + 1e-12 >= threshold)
        groups = components(similarity, threshold)
        matches[f"{threshold:.2f}"] = {
            "cross_pairs": len(left),
            "train_calls": len(set(left)),
            "validation_calls": len(set(right)),
            "crossing_components": len(set(groups[:cut]) & set(groups[cut:])),
            "same_label_pairs": int(
                np.count_nonzero(labels[left] == labels[cut + right])
            ),
            "same_language_pairs": int(
                np.count_nonzero(languages[left] == languages[cut + right])
            ),
        }
    closest = cross.argmax(axis=0)
    nearest = cross.max(axis=0)
    return {
        "idf_scope": "train_and_validation_for_descriptive_analysis",
        "group_protocol": GROUP_PROTOCOL,
        "thresholds": matches,
        "nearest_similarity": dict(
            zip(
                ("min", "p25", "median", "p75", "max"),
                np.quantile(nearest, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                strict=True,
            )
        ),
        "nearest_same_label": int(np.count_nonzero(labels[closest] == labels[cut:])),
        "nearest_same_language": int(
            np.count_nonzero(languages[closest] == languages[cut:])
        ),
        "validation_calls": len(nearest),
    }
