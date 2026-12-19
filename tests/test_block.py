import unittest

import numpy as np

from src.block import generate_full_pattern_matrix_in_blocks
from src.pattern_utils import generate_pattern_matrix


class TestGenerateFullPatternMatrixInBlocks(unittest.TestCase):
    def test_blocks_match_direct_computation(self):
        words = ["crane", "crate", "slate", "react", "trace"]
        expected = generate_pattern_matrix(words, words)
        for length in (1, 2, 3, len(words)):
            with self.subTest(length=length):
                blocked = generate_full_pattern_matrix_in_blocks(
                    words,
                    length=length,
                )
                np.testing.assert_array_equal(blocked, expected)


if __name__ == "__main__":
    unittest.main()
