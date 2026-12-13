"""Training-only shuffled labels with reproducible permutation provenance."""

import numpy as np

from src.data.splits import canonical, digest


class ShuffledTrainingLabels:
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.cache_fingerprints = dataset.cache_fingerprints
        examples = dataset.examples
        original = np.asarray([label for _, label, _ in examples], dtype=int)
        if set(original) != {0, 1} or len({example[0] for example in examples}) != len(
            examples
        ):
            raise ValueError(
                "shuffle requires unique training calls and both binary classes"
            )
        permutation = np.random.default_rng(seed).permutation(len(examples))
        self.labels = original[permutation].tolist()
        self.provenance = {
            "shuffle_seed": seed,
            "permutation_sha256": digest(
                canonical(
                    [
                        (target[0], examples[int(source)][0])
                        for target, source in zip(examples, permutation, strict=True)
                    ]
                )
            ),
            "changed_training_labels": int(np.count_nonzero(original != self.labels)),
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return {**self.dataset[index], "label": self.labels[index]}
