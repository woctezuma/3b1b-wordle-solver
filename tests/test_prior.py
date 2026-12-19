import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.prior


class TestGetWordFrequencies(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.freq_fname = Path(self.tmp_dir.name) / "freq.txt"
        self.map_fname = Path(self.tmp_dir.name) / "freq_map.json"
        self.freq_fname.write_text(
            "crane 1.0 2.0 3.0 4.0 5.0 6.0\nslate 6.0 5.0 4.0 3.0 2.0 1.0\n",
            encoding="utf8",
        )
        patcher = mock.patch.multiple(
            src.prior,
            get_word_freq_fname=mock.DEFAULT,
            get_word_freq_map_fname=mock.DEFAULT,
        )
        mocks = patcher.start()
        self.addCleanup(patcher.stop)
        mocks["get_word_freq_fname"].return_value = self.freq_fname
        mocks["get_word_freq_map_fname"].return_value = self.map_fname

    def test_regenerate_recomputes_from_frequency_file(self):
        self.map_fname.write_text(
            json.dumps({"crane": 999.0}),
            encoding="utf8",
        )
        freq_map = src.prior.get_word_frequencies("wordle", regenerate=True)
        self.assertAlmostEqual(freq_map["crane"], 4.0)
        self.assertAlmostEqual(freq_map["slate"], 3.0)

    def test_existing_map_is_loaded_without_regenerate(self):
        self.map_fname.write_text(
            json.dumps({"crane": 999.0}),
            encoding="utf8",
        )
        freq_map = src.prior.get_word_frequencies("wordle")
        self.assertEqual(freq_map, {"crane": 999.0})

    def test_missing_map_is_regenerated(self):
        freq_map = src.prior.get_word_frequencies("wordle")
        self.assertAlmostEqual(freq_map["crane"], 4.0)
        self.assertTrue(self.map_fname.exists())


class TestGetDefaultPriors(unittest.TestCase):
    def test_falls_back_to_true_prior_without_frequency_data(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "missing.txt"
            with (
                mock.patch.object(
                    src.prior,
                    "get_word_freq_fname",
                    return_value=missing,
                ),
                mock.patch.object(
                    src.prior,
                    "get_true_wordle_prior",
                    return_value={"crane": 1},
                ) as true_prior,
            ):
                priors = src.prior.get_default_priors("wordle")
        self.assertEqual(priors, {"crane": 1})
        true_prior.assert_called_once_with("wordle")

    def test_uses_frequency_priors_when_data_exists(self):
        with (
            tempfile.NamedTemporaryFile() as freq_file,
            mock.patch.object(
                src.prior,
                "get_word_freq_fname",
                return_value=freq_file.name,
            ),
            mock.patch.object(
                src.prior,
                "get_frequency_based_priors",
                return_value={"crane": 0.5},
            ) as freq_priors,
        ):
            priors = src.prior.get_default_priors("wordle")
        self.assertEqual(priors, {"crane": 0.5})
        freq_priors.assert_called_once_with("wordle")


if __name__ == "__main__":
    unittest.main()
