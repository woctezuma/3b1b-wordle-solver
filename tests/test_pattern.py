import unittest
from unittest import mock

import numpy as np

from src import pattern as pattern_mod
from src.pattern import (
    get_possible_words,
    pattern_to_int_list,
    pattern_to_string,
    patterns_to_string,
)
from src.pattern_utils import EXACT, MISPLACED, MISS, generate_pattern_matrix


def pattern_int(*colors):
    return int(np.dot(colors, 3 ** np.arange(len(colors))))


def compute_matrix(words1, words2, game_name):
    return generate_pattern_matrix(words1, words2)


class TestPatternConversion(unittest.TestCase):
    def test_int_list_is_ternary_digits(self):
        self.assertEqual(
            pattern_to_int_list(pattern_int(EXACT, MISS, MISPLACED, MISS, MISS)),
            [EXACT, MISS, MISPLACED, MISS, MISS],
        )

    def test_all_exact_is_max_pattern(self):
        self.assertEqual(pattern_to_int_list(3**5 - 1), [EXACT] * 5)

    def test_pattern_to_string_uses_emoji(self):
        self.assertEqual(
            pattern_to_string(pattern_int(MISS, EXACT, MISS, MISS, MISS)),
            "⬛🟩⬛⬛⬛",
        )

    def test_patterns_to_string_joins_lines(self):
        self.assertEqual(
            patterns_to_string([3**5 - 1, 0]),
            "🟩🟩🟩🟩🟩\n⬛⬛⬛⬛⬛",
        )


class TestGetPossibleWords(unittest.TestCase):
    def test_filters_words_by_pattern(self):
        word_list = ["crane", "crate", "slate"]
        guess = "crane"
        with mock.patch.object(
            pattern_mod,
            "get_pattern_matrix",
            side_effect=compute_matrix,
        ):
            crate_pattern = generate_pattern_matrix([guess], ["crate"])[0, 0]
            self.assertEqual(
                get_possible_words(guess, crate_pattern, word_list, "wordle"),
                ["crate"],
            )
            self.assertEqual(
                get_possible_words(
                    guess,
                    3**5 - 1,
                    word_list,
                    "wordle",
                ),
                ["crane"],
            )


class TestPatternCachePerGame(unittest.TestCase):
    def setUp(self):
        pattern_mod.PATTERN_GRID_DATA.clear()
        self.addCleanup(pattern_mod.PATTERN_GRID_DATA.clear)

    def test_other_game_does_not_use_cached_grid(self):
        pattern_mod.PATTERN_GRID_DATA["wordle"] = {
            "grid": np.zeros((1, 1), dtype=np.uint8),
            "words_to_index": {"crane": 0},
        }
        pattern = pattern_mod.get_pattern("crane", "crane", "dungleon")
        self.assertEqual(pattern, 3**5 - 1)


if __name__ == "__main__":
    unittest.main()
