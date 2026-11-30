# 3b1b's Wordle solver

[![Code Quality][codacy-image]][codacy]

This repository contains Python code to solve Wordle puzzles with information theory.

## Requirements

- Install the latest version of [Python 3.X][python-download-url] (at least version 3.10).
- Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

To print an exhaustive list of command-line arguments, run:

```bash
python simulations.py --help
```

Choose the game with `--game-name`:

```bash
python simulations.py --game-name wordle
```

```bash
python simulations.py --game-name dungleon
```

Alternatively, run [`wordle_solver.ipynb`][colab-notebook]
[![Open In Colab][colab-badge]][colab-notebook]

## Testing

Run the test suite with:

```bash
python -m unittest discover -s tests -t .
```

## Results

Results are shown [on the Wiki][wiki-results].

For example, the top opening guesses for Wordle (uniform prior over the possible answers, ranked by expected score) are:

| Rank | Guess | Expected score | Entropy (bits) |
| ---: | :---- | -------------: | -------------: |
| 1 | soare | 3.6646 | 5.8860 |
| 2 | raise | 3.6646 | 5.8779 |
| 3 | roate | 3.6650 | 5.8828 |
| 4 | raile | 3.6676 | 5.8657 |
| 5 | reast | 3.6676 | 5.8655 |

## References

- 3Blue1Brown, [*Solving Wordle using information theory*][youtube-video], posted on Youtube on February 6, 2022,
- [`3b1b/videos`][youtube-supplementary-code]: supplementary code (in Python) accompanying the aforementioned video,
- [`woctezuma/dungleon-bot`][dungleon-bot]: the application of different solvers to [Dungleon][dungleon-rules],
- [`woctezuma/Wordle-Bot`][wordle-bot-python-fork]: an extremely slow solver, mentioning some results.

<!-- Definitions -->

[codacy]: <https://www.codacy.com/gh/woctezuma/3b1b-wordle-solver/dashboard>
[codacy-image]: <https://app.codacy.com/project/badge/Grade/ff156cc6b4604ba1a7527448480a118a>

[python-download-url]: <https://www.python.org/downloads/>
[colab-notebook]: <https://colab.research.google.com/github/woctezuma/3b1b-wordle-solver/blob/colab/wordle_solver.ipynb>
[colab-badge]: <https://colab.research.google.com/assets/colab-badge.svg>
[wiki-results]: <https://github.com/woctezuma/3b1b-wordle-solver/wiki>

[youtube-video]: <https://www.youtube.com/watch?v=v68zYyaEmEA>
[youtube-supplementary-code]: <https://github.com/3b1b/videos/tree/master/_2022/wordle>
[dungleon-bot]: <https://github.com/woctezuma/dungleon-bot>
[dungleon-rules]: <https://github.com/woctezuma/dungleon/wiki/Rules>
[wordle-bot-python-fork]: <https://github.com/woctezuma/Wordle-Bot>
