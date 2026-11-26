# data

`games/` holds the 325 simulated games, one pickle per game (`game_00000.pkl` ... `game_00324.pkl`, 11 MB in
total). They are made by `scripts/02_generate_games.py`.

The easiest way to use them is through `pooladvice.dataset.load`, which stacks every table of every game into
one dict of arrays:

```python
from pooladvice import dataset as ds

D, games = ds.load()            # D["balls"].shape == (5757, 16, 4)
test = D["split"] == "test"
```

## One game

```python
{"game": 17, "skills": ["beginner", "expert"], "split": "train", "records": [...]}
```

`skills` gives the skill of player 0 and player 1. Games whose id ends in 0 are test, 1 is validation, the
rest are train.

## One record (one table, before a shot)

| key | shape | meaning |
|---|---|---|
| `balls` | (16, 4) | x, y, on table, type (0 cue, 1 own, 2 opponent, 3 eight, 4 open table). Row 0 is the cue ball, row k is ball k |
| `cands` | (24, 9) | candidate shots: target ball, pocket, speed index, angular tolerance (deg), cut angle, cue-target distance, target-pocket distance, speed (m/s), aim angle |
| `mask` | (24,) | which candidate rows are real (a table can have fewer than 24) |
| `labels` | (3, 24) | success rate of each candidate over 16 noisy replays, for beginner / intermediate / expert |
| `fresh` | (3, 24) | a second, independent set of 16 replays. Test games only (NaN elsewhere), used to score advice |
| `skill_self`, `skill_opp` | int | skill of the shooter and of the opponent (0 beginner, 1 intermediate, 2 expert) |
| `bih`, `open` | bool | shooter has ball in hand; groups not assigned yet |
| `choice` | int | candidate the shooter played (best label for their skill), -1 if none |
| `win` | 0/1 | did the shooter win the game |
| `game`, `shot`, `shooter`, `n_cand` | int | bookkeeping |

The constants behind these columns (pocket names, speeds, skill noise) are at the top of `pooladvice/sim.py`.
