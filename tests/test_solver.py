import unittest
from unittest import mock

import src.entropy
from src.pattern_utils import generate_pattern_matrix
from src.solver import (
    entropy_to_expected_score,
    get_expected_scores,
    get_weights,
    optimal_guess,
)


def compute_matrix(words1, words2, game_name):
    return generate_pattern_matrix(words1, words2)


class TestGetWeights(unittest.TestCase):
    def test_normalizes_priors(self):
        weights = get_weights(["ab", "ba"], {"ab": 1.0, "ba": 3.0})
        self.assertAlmostEqual(weights[0], 0.25)
        self.assertAlmostEqual(weights[1], 0.75)

    def test_zero_total_gives_zeros(self):
        weights = get_weights(["ab"], {"ab": 0.0})
        self.assertEqual(weights.tolist(), [0.0])


class TestEntropyToExpectedScore(unittest.TestCase):
    def test_zero_entropy_means_certain_guess(self):
        self.assertAlmostEqual(entropy_to_expected_score(0), 1.0)

    def test_increases_with_entropy(self):
        self.assertLess(
            entropy_to_expected_score(1),
            entropy_to_expected_score(2),
        )


class TestSolverWithSyntheticWords(unittest.TestCase):
    def setUp(self):
        self.words = ["ab", "ba", "aa", "bb"]
        self.priors = dict.fromkeys(self.words, 1.0)
        patcher = mock.patch.object(
            src.entropy,
            "get_pattern_matrix",
            side_effect=compute_matrix,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_expected_scores_shape(self):
        scores = get_expected_scores(self.words, self.words, self.priors, "wordle")
        self.assertEqual(scores.shape, (len(self.words),))

    def test_max_information_breaks_ties_by_order(self):
        guess = optimal_guess(
            self.words,
            self.words,
            self.priors,
            "wordle",
            purely_maximize_information=True,
        )
        self.assertEqual(guess, "ab")

    def test_single_possibility_is_returned_directly(self):
        guess = optimal_guess(
            self.words,
            ["ba"],
            self.priors,
            "wordle",
            purely_maximize_information=True,
        )
        self.assertEqual(guess, "ba")


if __name__ == "__main__":
    unittest.main()
