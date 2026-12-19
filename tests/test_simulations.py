import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import simulations
import src.entropy
import src.pattern
from src.pattern_utils import generate_pattern_matrix


def compute_matrix(words1, words2, game_name):
    return generate_pattern_matrix(words1, words2)


class TestSimulateGames(unittest.TestCase):
    def setUp(self):
        self.all_words = ["crane", "crate", "slate", "react", "trace"]
        self.short_words = ["crane", "slate"]
        self.priors = dict.fromkeys(self.all_words, 1.0)
        src.pattern.PATTERN_GRID_DATA.clear()
        self.addCleanup(src.pattern.PATTERN_GRID_DATA.clear)
        for module in (src.pattern, src.entropy):
            patcher = mock.patch.object(
                module,
                "get_pattern_matrix",
                side_effect=compute_matrix,
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        for name, side_effect in (
            (
                "get_word_list",
                lambda _game_name, short=False: (
                    self.short_words if short else self.all_words
                ),
            ),
            ("get_default_priors", lambda _game_name: self.priors),
        ):
            patcher = mock.patch.object(
                simulations,
                name,
                side_effect=side_effect,
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_default_call_plays_games_and_saves_results(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            results_dir = Path(tmp_dir) / "simulation_results"
            with mock.patch.object(
                simulations,
                "get_simulation_results_folder",
                return_value=results_dir,
            ):
                result, _ = simulations.simulate_games(
                    "wordle",
                    test_set=list(self.short_words),
                    quiet=True,
                    results_file="results.json",
                    next_guess_map_file="map.json",
                )
            self.assertTrue((results_dir / "results.json").exists())
            self.assertTrue((results_dir / "map.json").exists())
            with (results_dir / "results.json").open(encoding="utf8") as fp:
                saved = json.load(fp)
        self.assertEqual(saved["total_guesses"], result["total_guesses"])
        self.assertEqual(
            [game["answer"] for game in result["game_results"]],
            self.short_words,
        )
        self.assertEqual(
            result["average_score"],
            result["total_guesses"] / len(self.short_words),
        )
        self.assertEqual(
            sum(result["score_distribution"]),
            len(self.short_words),
        )
        for game in result["game_results"]:
            self.assertEqual(game["score"], len(game["guesses"]) + 1)

    def test_empty_test_set_falls_back_to_short_list(self):
        result, _ = simulations.simulate_games(
            "wordle",
            test_set=[],
            quiet=True,
        )
        self.assertEqual(
            len(result["game_results"]),
            len(self.short_words),
        )


if __name__ == "__main__":
    unittest.main()
