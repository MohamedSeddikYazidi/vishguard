"""Fixed diagnostic baselines with training-only preprocessing."""

import numpy as np
import soundfile
import yaml
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.splits import digest, normalized
from src.training.metrics import binary_metrics, by_language
from src.training.similarity import char_vectorizer

FEATURES = (
    "word_count",
    "character_count",
    "duration",
    "sampling_rate",
    "channel_count",
)
THRESHOLD = 0.5


def baseline_specs(path):
    configs = yaml.safe_load(path.read_bytes())
    if not isinstance(configs, dict) or not configs:
        raise ValueError("invalid baseline configuration")
    for name, spec in configs.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise TypeError("invalid baseline configuration")
        if set(spec) == {"features"}:
            features = spec["features"]
            if (
                not isinstance(features, list)
                or not features
                or any(feature not in FEATURES for feature in features)
                or len(set(features)) != len(features)
            ):
                raise ValueError("baseline contains an unsupported predictor")
        elif (
            set(spec) != {"tfidf", "estimator"}
            or spec["tfidf"] not in ("char", "word")
            or spec["estimator"] not in ("nearest_neighbor", "logistic_regression")
        ):
            raise ValueError("invalid baseline configuration")
    return configs


def metadata_matrix(samples, features):
    if not features or any(name not in FEATURES for name in features):
        raise ValueError("baseline contains an unsupported predictor")
    columns = []
    use_audio = any(name not in FEATURES[:2] for name in features)
    for sample in samples:
        text = normalized(sample["text"])
        row = {"word_count": len(text.split()), "character_count": len(text)}
        if use_audio:
            header = soundfile.info(sample["audio"])
            row.update(
                duration=header.duration,
                sampling_rate=header.samplerate,
                channel_count=header.channels,
            )
        columns.append([row[name] for name in features])
    return np.asarray(columns, dtype=np.float64)


def evaluate_baseline(samples, spec, seed):
    train, val = samples["train"], samples["val"]
    if any(
        row["partition"] != name for name, cohort in samples.items() for row in cohort
    ) or set(samples) != {"train", "val"}:
        raise ValueError("baselines accept only frozen train and val cohorts")
    ids = [row["id"] for row in train + val]
    if len(ids) != len(set(ids)):
        raise ValueError("baseline cohorts contain duplicate call IDs")
    y_train = np.asarray([row["label"] for row in train], dtype=int)
    labels = np.asarray([row["label"] for row in val], dtype=int)
    if set(y_train) != {0, 1} or len(val) == 0 or not np.isin(labels, [0, 1]).all():
        raise ValueError(
            "expected both training classes and nonempty binary validation"
        )
    preprocessing = {
        "fit_partition": "train",
        "normalization": "nfkc_casefold_whitespace_v1",
    }
    neighbor = private_neighbors = None
    probabilities = losses = hard_predictions = None

    if "features" in spec:
        scaler = StandardScaler()
        train_features = metadata_matrix(train, spec["features"])
        val_features = metadata_matrix(val, spec["features"])
        x_train = scaler.fit_transform(train_features)
        x_val = scaler.transform(val_features)
        preprocessing.update(
            features=spec["features"],
            scaler="StandardScaler",
            means=scaler.mean_.tolist(),
            scales=scaler.scale_.tolist(),
            train_feature_sha256=digest(train_features.astype("<f8").tobytes()),
            validation_feature_sha256=digest(val_features.astype("<f8").tobytes()),
        )
    else:
        vectorizer = (
            char_vectorizer()
            if spec["tfidf"] == "char"
            else TfidfVectorizer(ngram_range=(1, 2))
        )
        x_train = vectorizer.fit_transform(normalized(row["text"]) for row in train)
        x_val = vectorizer.transform(normalized(row["text"]) for row in val)
        preprocessing.update(
            analyzer=vectorizer.analyzer,
            ngram_range=list(vectorizer.ngram_range),
            vocabulary_size=len(vectorizer.vocabulary_),
            idf="smooth",
            norm="l2",
        )

    if spec.get("estimator") == "nearest_neighbor":
        similarity = (x_val @ x_train.T).toarray()
        # Break ties using only transcript content. Identical transcripts retain
        # frozen training order, and the frozen protocol rejects mixed labels.
        order = sorted(
            range(len(train)),
            key=lambda index: digest(normalized(train[index]["text"]).encode("utf-8")),
        )
        scored = similarity[:, order]
        winner = np.asarray(order)[scored.argmax(axis=1)]
        maxima = scored.max(axis=1)
        hard_predictions = y_train[winner]
        private_neighbors = [
            {
                "call_id": row["id"],
                "nearest_training_call_id": train[index]["id"],
                "cosine_similarity": float(score),
                "class_agrees": bool(prediction == row["label"]),
            }
            for row, index, score, prediction in zip(
                val, winner, maxima, hard_predictions, strict=True
            )
        ]
        neighbor = {
            "cosine_quantiles": np.quantile(maxima, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            "class_agreement": int(np.count_nonzero(hard_predictions == labels)),
            "language_agreement": sum(
                row["language"] == train[i]["language"]
                for row, i in zip(val, winner, strict=True)
            ),
            "ties": int(np.count_nonzero((scored == maxima[:, None]).sum(axis=1) > 1)),
            "zero_similarity": int(np.count_nonzero(maxima == 0)),
        }
        preprocessing["tie_policy"] = (
            "lowest_normalized_transcript_sha256_then_frozen_training_order"
        )
    else:
        estimator = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, random_state=seed
        )
        estimator.fit(x_train, y_train)
        logits = estimator.decision_function(x_val)
        probabilities = expit(logits)
        losses = np.logaddexp(0, logits) - labels * logits
        preprocessing.update(
            estimator="LogisticRegression",
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            threshold=THRESHOLD,
        )

    report = binary_metrics(
        labels, probabilities, losses, THRESHOLD, hard_predictions=hard_predictions
    )
    report["languages"] = by_language(
        labels,
        probabilities,
        losses,
        [row["language"] for row in val],
        THRESHOLD,
        hard_predictions=hard_predictions,
    )
    report["train_support"] = {
        "legitimate": int(np.count_nonzero(y_train == 0)),
        "fraudulent": int(np.count_nonzero(y_train == 1)),
    }
    if neighbor is not None:
        report["nearest_neighbor"] = neighbor
    return (
        report,
        {
            "labels": labels,
            "probabilities": probabilities,
            "neighbors": private_neighbors,
        },
        preprocessing,
    )
