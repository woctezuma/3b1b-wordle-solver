import unittest
from unittest import mock

import numpy as np

import src.entropy
from src.pattern_utils import generate_pattern_matrix


def compute_matrix(words1, words2, game_name):
    return generate_pattern_matrix(words1, words2)


class TestGetPatternDistributions(unittest.TestCase):
    def test_weights_are_bucketed_by_pattern(self):
        possible = ["ab", "ba", "aa", "bb"]
        weights = np.array([0.1, 0.2, 0.3, 0.4])
        with mock.patch.object(
            src.entropy,
            "get_pattern_matrix",
            side_effect=compute_matrix,
        ):
            dist = src.entropy.get_pattern_distributions(
                ["ab"],
                possible,
                weights,
                "wordle",
            )
        self.assertEqual(dist.shape, (1, 3**5))
        patterns = generate_pattern_matrix(["ab"], possible)[0]
        for j, pattern in enumerate(patterns):
            self.assertAlmostEqual(dist[0, pattern], weights[j])
        self.assertAlmostEqual(dist.sum(), weights.sum())


class TestEntropyOfDistributions(unittest.TestCase):
    def test_uniform_distribution_has_max_entropy(self):
        dist = np.array([[0.25, 0.25, 0.25, 0.25]])
        self.assertAlmostEqual(
            src.entropy.entropy_of_distributions(dist)[0],
            2.0,
        )

    def test_point_mass_has_zero_entropy(self):
        dist = np.array([[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(src.entropy.entropy_of_distributions(dist)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
