import unittest

import numpy as np

from src.features.sequences import compress, latent_length, windows


class SequenceTests(unittest.TestCase):
    def test_windows_cover_tail_without_duplicates(self):
        for length in (1, 10, 20, 21, 42):
            parts = list(windows(length, 20, 2))
            self.assertEqual(
                {i for a, b in parts for i in range(a, b)}, set(range(length))
            )
            self.assertEqual(parts[-1][1], length)

    def test_compression_partitions_all_positions(self):
        x = np.arange(130 * 3).reshape(130, 3)
        values, meta = compress(x)
        self.assertEqual(values.shape, (128, 3))
        self.assertEqual(
            [i for a, b in meta["regions"] for i in range(a, b)], list(range(130))
        )
        np.testing.assert_array_equal(compress(x[:10])[0], x[:10])
        with self.assertRaises(ValueError):
            compress(np.array([[float("nan")]]))

    def test_latent_convolution_length(self):
        self.assertEqual(
            latent_length(16000, [10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]), 49
        )
