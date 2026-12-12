# scripts

One script per experiment, numbered in the order they run. Run them from the repository root
(`python scripts/05_evaluate.py`). `run_all.sh` runs everything in order, with every training run.

The data and results are already in the repository, so you only need 05-08, 12 and 13, which run in minutes
from the stored files. 01, 02, 04 and 09-11 simulate or train: from a few minutes per training run to about a
day for the rollouts.

| script | reads | writes |
|---|---|---|
| `01_pilot_noise.py` | | `results/pilot_noise.json` |
| `02_generate_games.py 325` | | `data/games/` |
| `03_baselines.py` | `data/` | `results/heuristic.json`, `results/preds/LogReg.npz`, `BaseRate.npz` |
| `04_train.py --arch A --seed s` | `data/` | `results/preds/<run>`, `results/models/<run>.pt` |
| `05_evaluate.py` | `results/preds/` | `results/metrics.json` |
| `06_skill_analysis.py` | `results/preds/` | `results/skill_analysis.json` |
| `07_win_cv.py` | `data/` | `results/win_cv.json` |
| `08_speed.py` | `results/models/` | `results/speed.json` |
| `09_full_games.py` | Set Transformer seed 0 | `results/followup/full_games.jsonl` |
| `10_rollouts.py` | Set Transformer seed 0 | `results/followup/rollouts.jsonl` |
| `11_unseen_skill_labels.py` | `data/` | `results/followup/skill_labels.jsonl` |
| `12_followup_summary.py` | `results/followup/` | `results/followup/summary.json` |
| `13_figures.py` | `results/` | `figures/` |
| `14_calibration.py` | `data/`, `results/models/` | `results/calibration.json` |

`04_train.py --help` lists the training options. The ones used for the poster:

```bash
python scripts/04_train.py --arch SetTransformer --seed 0                 # main run
python scripts/04_train.py --arch SetTransformer --seed 0 --agnostic      # no skill in the shot head
python scripts/04_train.py --arch SetTransformer --seed 0 --frac 0.25     # learning curve
python scripts/04_train.py --arch SetTransformer --seed 0 --label-shots 4 --out results/followup
python scripts/04_train.py --arch SetTransformer --seed 0 --fold 2 --rollout-win --out results/followup
```

The simulation scripts (09-11) append one line per finished item, so they can be stopped and restarted.
They take the number of worker processes as an optional argument.
