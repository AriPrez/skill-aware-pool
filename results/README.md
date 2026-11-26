# results

Everything the poster numbers come from. `notebooks/3_reproduce_poster.ipynb` reads these files and prints
every number; nothing here needs to be re-run to inspect the results.

## Metrics (JSON)

| file | made by | contents |
|---|---|---|
| `pilot_noise.json` | `01_pilot_noise.py` | best-shot success as a function of aim noise (how the skill levels were picked) |
| `heuristic.json` | `03_baselines.py` | success of each speed on the training set, and the speed the heuristic uses |
| `metrics.json` | `05_evaluate.py` | main table: advice success per model and skill, gains over the heuristic, shot-head error, win log loss |
| `skill_analysis.json` | `06_skill_analysis.py` | advice computed for skill b, played by skill a (3x3 matrix), and how often the advice changes |
| `win_cv.json` | `07_win_cv.py` | 5-fold CV log loss of the base rate, skill matchup and logistic regression |
| `speed.json` | `08_speed.py` | milliseconds per table for each network and for the search |

## Trained models

`preds/<run>.npz` holds the test-set predictions of one run:

- `win` (n_test,): predicted probability that the shooter wins
- `cand` (n_test, 3, 24): predicted success of every candidate, for each skill
- `test_idx`: row indices into `dataset.load()`, so predictions line up with the data
- `new_<level>` (n_test, 24), `_cont` runs only: predicted success for the 4 skill levels never seen in training

`preds/<run>.json` has the training curve (`hist`), training time, number of training tables and of parameters.

`models/<run>.pt` are the weights of the 12 main runs (4 architectures x seeds 0-2). Load one with
`pooladvice.models.load_model("results/models/SetTransformer_f1.0_s0.pt", "SetTransformer")`.

Run names read `arch[_agn][_cont][_winroll][_foldk][_Ln]_f{frac}_s{seed}`:

| part | meaning |
|---|---|
| `_agn` | skill-agnostic shot head (no skill input) |
| `_cont` | skill given as continuous noise levels instead of one-hot |
| `_winroll` | win head trained on rollout labels |
| `_foldk` | fold k of the 5-fold CV by game |
| `_Ln` | training labels from n replays instead of 16 |
| `_f0.25` | fraction of training games used |

`LogReg.npz` and `BaseRate.npz` are the non-deep baselines, same format.

## followup/

Experiments added after the first results, summarised by `12_followup_summary.py` into `followup/summary.json`.

| file | made by | one line per |
|---|---|---|
| `full_games.jsonl` | `09_full_games.py` | full game, Set Transformer vs heuristic: `skill`, seed `i`, `swap` (1 if the network plays second), `net_won`, `shots` |
| `rollouts.jsonl` | `10_rollouts.py` | table `j` (row of `dataset.load()`): whether the shooter won each of 16 simulated endings (`wins`), their lengths |
| `skill_labels.jsonl` | `11_unseen_skill_labels.py` | test table `j`: two halves of labels for each of the 4 unseen skill levels |
| `preds/` | `04_train.py --out results/followup` | extra runs (label noise, seeds 3-4, continuous skill, CV folds, rollout win labels) |

The weights of the follow-up runs are not kept (they are in `.gitignore`).

## train_curve/

A rerun of the Set Transformer (seed 0) that also logs the training loss at each epoch (the main runs only
logged the validation loss). Used by the `training_loss` figure. Its weights are not kept.
