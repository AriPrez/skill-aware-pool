# Skill-Aware Shot Advice and Win Prediction for Pool Beginners

COMP 576 Deep Learning, Rice University, Fall 2026. Yuri Ishitoya, Ari Prezerowitz, Arjun Naik.

An expert's safest shot can be a bad bet for a beginner. We train networks that, given a pool table and the
player's skill, predict how likely each possible shot is to go in (and recommend the best one) and how likely
the player is to win the game. Labels come from a physics simulator: every candidate shot is replayed 16 times
with the player's execution noise. The networks learn to imitate this search, about 16,000 times faster.

![poster](poster/poster.png)

## Main results

| | beginner | intermediate | expert |
|---|---|---|---|
| Geometric heuristic | 23.2 % | 49.4 % | 71.7 % |
| **Set Transformer** | **30.2 %** | **59.6 %** | **81.8 %** |
| Simulator search (5.6 s per table) | 29.3 % | 61.1 % | 86.0 % |

Success of the recommended shot on 554 test tables, scored with 16 fresh replays per table.

- The Set Transformer recovers 85 % of the search's gain over the heuristic, in 0.36 ms instead of 5.6 s.
- In full games against the heuristic it wins 58.6 / 56.3 / 59.0 % (beginner / intermediate / expert).
- Advice computed for the wrong skill always costs points, but the best shot only changes on ~20 % of tables.
- Win prediction is hard: the network only beats logistic regression (log loss 0.604 vs 0.621) when trained
  on rollout labels (wins in 16 simulated endings) instead of the single game outcome.

## Setup

Python 3.10 to 3.13 (pooltool 0.6.0 does not install on newer versions).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks]"
```

The dataset (`data/games/`, 11 MB), the trained models of the main runs and every prediction file behind the
poster are in the repository, so nothing has to be re-run to inspect the results.

## Notebooks

| notebook | what it shows |
|---|---|
| [`1_simulator_and_data`](notebooks/1_simulator_and_data.ipynb) | the dataset, one table, its candidate shots, running the simulator search and a noisy shot |
| [`2_models_and_advice`](notebooks/2_models_and_advice.ipynb) | the four networks, advice on a table for each skill, training a small model, playing a full game |
| [`3_reproduce_poster`](notebooks/3_reproduce_poster.ipynb) | every number and figure on the poster, from `results/` |

## Code

```
pooladvice/          the library
  sim.py             8-ball rules on top of pooltool, noisy shots, candidate shots, simulator search, games
  dataset.py         loading the games, network input features, mirror augmentation
  models.py          MLP, DeepSets, Set Transformer, CNN, all with the same win head and shot head
  training.py        training loop for one model
  policies.py        shot choice during a game: network advice, heuristic, search
  plot.py            drawing a table
scripts/             one script per experiment, numbered in the order they run
data/games/          325 simulated games, one pickle per game
results/             predictions, model weights and metrics (JSON) behind the poster
  followup/          full games, rollout win labels, unseen skill levels, extra training runs
figures/             poster figures (scripts/13_figures.py)
poster/              the poster
report/              the final report (LaTeX, IEEE format)
```

`pooladvice/` has a README with the main functions of each module and short examples. `data/`, `results/` and
`scripts/` each have a short README with the file formats and what produces them.
`figures/` has one showing every figure, including the training loss curves and the loss formula.

**How a table is labelled.** For the player to shoot, `sim.list_candidates` keeps the 8 easiest unobstructed
ball-pocket pairs (largest angular tolerance) at 3 speeds, so up to 24 candidates. `sim.search` replays each
candidate 16 times with the noise of each skill level; the success rate is the label. A shot succeeds if the
cue ball hits the target first, the target drops in the chosen pocket, and neither the cue ball nor the 8
(unless it is the target) is pocketed.

**Skill levels** are Gaussian noise on aim angle, speed and spin (`sim.SKILLS`):

| | aim (deg) | speed | spin |
|---|---|---|---|
| beginner | 1.5 | 10 % | 0.10 R |
| intermediate | 0.4 | 5 % | 0.04 R |
| expert | 0.12 | 2 % | 0.015 R |

**Models.** Every network has a table encoder and two heads. The win head sees the table and the context (both
skills, ball in hand, open table). The shot head sees the table, one candidate and the shooter's skill, and
outputs that shot's success probability. The encoders differ in how they read the 16 balls: flattened slots
(MLP), an unordered set (DeepSets, Set Transformer) or a 64x32 image (CNN). Both heads are trained with binary
cross-entropy on soft labels, with 4x mirror augmentation.

**Splits.** Games, not tables, are split: game ids ending in 0 are test (32 games), ending in 1 are validation
(33 games), the rest train (260 games). Test tables carry a second set of 16 replays (`fresh`) used only to
score advice, so the simulator search is not scored on the same noise it used to choose.

## Reproducing everything

`scripts/run_all.sh` lists every command in order. Main steps:

```bash
python scripts/02_generate_games.py 325             # dataset, ~2 h on 8 cores (~20 CPU hours)
python scripts/03_baselines.py
python scripts/04_train.py --arch SetTransformer --seed 0   # one of 27 runs, 5-17 min each
python scripts/05_evaluate.py                       # -> results/metrics.json
python scripts/13_figures.py
```

`python scripts/04_train.py --help` lists the training options (skill-agnostic head, fraction of training
games, label noise, continuous skill input, rollout win labels, 5-fold CV).

Simulations are reproducible: the same seed gives the same game. pooltool draws from Python's and NumPy's
global random generators, so `sim.seed_pooltool` seeds them from the game's generator before every rack and
every shot. The stored dataset and follow-up simulations were generated before this was added, so re-running
`02_generate_games.py` gives different games with the same statistics. Every analysis of the stored data
reproduces the poster exactly.

## Simplifications

No safeties, bank shots, call-shot or cushion-after-contact rule. Players are equally good at reading the
table; skill only changes how precisely a shot is executed. Everything is in simulation.

## References

1. E. Kiefl. Pooltool: a Python package for realistic billiards simulation. *JOSS*, 2024.
2. C. Archibald, A. Altman, M. Greenspan, Y. Shoham. Computational pool: a new challenge for game theory pragmatics. *AI Magazine*, 2010.
3. M. Zaheer et al. Deep Sets. *NeurIPS*, 2017.
4. J. Lee et al. Set Transformer. *ICML*, 2019.
