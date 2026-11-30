import unittest

import numpy as np

from src.pattern_utils import (
    EXACT,
    MISPLACED,
    MISS,
    generate_pattern_matrix,
    words_to_int_arrays,
)


def pattern_int(*colors):
    return int(np.dot(colors, 3 ** np.arange(len(colors))))


class TestWordsToIntArrays(unittest.TestCase):
    def test_letters_become_ordinals(self):
        arr = words_to_int_arrays(["ab", "cd"])
        self.assertEqual(
            arr.tolist(),
            [[ord("a"), ord("b")], [ord("c"), ord("d")]],
        )


class TestGeneratePatternMatrix(unittest.TestCase):
    def test_identical_words_are_all_exact(self):
        grid = generate_pattern_matrix(["crane"], ["crane"])
        self.assertEqual(grid[0, 0], pattern_int(EXACT, EXACT, EXACT, EXACT, EXACT))

    def test_disjoint_letters_are_all_miss(self):
        grid = generate_pattern_matrix(["abcde"], ["fghij"])
        self.assertEqual(grid[0, 0], pattern_int(MISS, MISS, MISS, MISS, MISS))

    def test_mixed_pattern(self):
        grid = generate_pattern_matrix(["crane"], ["crate"])
        self.assertEqual(grid[0, 0], pattern_int(EXACT, EXACT, EXACT, MISS, EXACT))

    def test_exact_match_consumes_letter(self):
        grid = generate_pattern_matrix(["allay"], ["alley"])
        self.assertEqual(grid[0, 0], pattern_int(EXACT, EXACT, EXACT, MISS, EXACT))

    def test_yellow_matches_with_duplicate_letters(self):
        grid = generate_pattern_matrix(["speed"], ["erase"])
        self.assertEqual(
            grid[0, 0],
            pattern_int(MISPLACED, MISS, MISPLACED, MISPLACED, MISS),
        )

    def test_green_and_multiple_yellows(self):
        grid = generate_pattern_matrix(["abbey"], ["babes"])
        self.assertEqual(
            grid[0, 0],
            pattern_int(MISPLACED, MISPLACED, EXACT, EXACT, MISS),
        )

    def test_matrix_shape(self):
        grid = generate_pattern_matrix(["crane", "slate"], ["crane", "crate"])
        self.assertEqual(grid.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
