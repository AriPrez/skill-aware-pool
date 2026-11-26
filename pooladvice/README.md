# pooladvice

The library behind every script and notebook. Six modules, used in this order:

```
sim.py  ->  dataset.py  ->  models.py  ->  training.py
  |                            |
  +-------- policies.py <------+          plot.py (drawing only)
```

- `sim` plays 8-ball in pooltool and labels tables. It knows nothing about networks.
- `dataset` turns the saved games into arrays and network inputs.
- `models` holds the four networks, `training` trains one of them.
- `policies` picks a shot during a game (network, heuristic or search), using `sim` and `models`.

## sim.py: the game

Constants at the top: table size, pockets, the 3 speeds, the skill levels (`SKILLS`: noise on aim, speed and
spin) and the 4 levels never seen in training (`UNSEEN_SKILLS`).

| function | what it does |
|---|---|
| `new_rack(rng)` | a racked table |
| `legal_targets(table, group)` | balls the shooter may hit (`group` is `None`, `"solids"` or `"stripes"`) |
| `list_candidates(table, targets)` | up to 24 candidate shots: 8 easiest unobstructed ball-pocket pairs x 3 speeds, easiest first |
| `execute(table, phi, V0, skill, rng)` | one shot with the player's noise -> (table after, first ball hit, pocketed balls) |
| `shot_success(cand, first, pocketed)` | did the shot work (right ball first, right pocket, no scratch, no early 8) |
| `search(table, cands, skill, n_exec, rng)` | success rate of every candidate over `n_exec` noisy executions (the labels) |
| `play(...)`, `new_game(skills, policies, rng)` | play a game; `policies[p](turn)` returns the index of the chosen candidate |
| `generate_game(game_id, skills, rng)` | one labelled game for the dataset |
| `encode_state`, `encode_cands` | table and candidates as arrays, the format stored in `data/games/` |
| `table_from_balls(balls)` | rebuild a table from a stored (16, 4) array |
| `seed_pooltool(rng)` | seeds pooltool's global generators, so a seed always gives the same game |

## dataset.py: from games to network inputs

| function | what it does |
|---|---|
| `load()` | all tables of `data/games/` as one dict of arrays (keys listed in `data/README.md`) |
| `ball_feats`, `cand_feats`, `context` | the inputs of the networks: (16, 8) per table, (24, 22) per candidate, (8,) context |
| `render` | the table as a 64x32 image, for the CNN |
| `mirror` | left-right / top-bottom mirror of a table (4x data augmentation) |
| `skill_code` | skill as 3 continuous numbers instead of one-hot |
| `game_folds` | 5-fold split by game |

## models.py: the networks

`MLP`, `DeepSets`, `SetTransformer` and `CNN` differ only in how they encode the table. All end in the same
`Heads`: a win head on [table, context] and a shot head on [table, candidate, skill]. Every model is called as

```python
win_logit, shot_logits = model(balls, ctx, cand, skill, img)   # (B,), (B, 24)
```

`load_model(path, arch)` loads trained weights from `results/models/`.

## training.py

`train(arch, seed, ...)` trains one model and writes its test predictions to `results/preds/` and its weights to
`results/models/`. `scripts/04_train.py` is the command-line wrapper; its `--help` lists the options.

## policies.py: choosing a shot in a game

`NetworkAdvice()` (Set Transformer, seed 0 by default), `Heuristic(speed_idx)` and `Search()` all take a `turn`
and return a candidate index, so they can be passed to `sim.play` / `sim.new_game`. `NetworkAdvice.predict` also
returns the win probability and the score of every candidate.

## plot.py

`draw_table(balls, shots)` draws a table and, optionally, some candidate shots as arrows.

## Examples

Run from the repository root.

Advice on a test table, for each skill:

```python
import numpy as np
from pooladvice import dataset as ds, sim
from pooladvice.policies import NetworkAdvice

D, _ = ds.load()
j = np.where((D["split"] == "test") & D["mask"].any(1))[0][0]
table = sim.table_from_balls(D["balls"][j])
group = sim.groups_from_record(dict(open=D["open"][j], balls=D["balls"][j]))[0]
cands = sim.list_candidates(table, sim.legal_targets(table, group))

net = NetworkAdvice()
for skill in sim.SKILL_NAMES:
    win, scores = net.predict(table, group, cands, skill, skill, False, skill)
    best = cands[int(np.argmax(scores))]
    print(f"{skill}: ball {best['target']} into {best['pocket']}, win probability {win:.2f}")
```

A full game between two beginners, one following the network and one the heuristic:

```python
from pooladvice.policies import Heuristic

winner, n_shots = sim.new_game(["beginner", "beginner"], [NetworkAdvice(), Heuristic(0)],
                               np.random.default_rng(0))
```

Training a small model (a few minutes):

```python
from pooladvice.training import train

model, info = train("DeepSets", seed=0, frac=0.25, epochs=10, out="/tmp/pool_runs")
```
