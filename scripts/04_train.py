"""Train one model. Examples:

    python scripts/04_train.py --arch SetTransformer --seed 0
    python scripts/04_train.py --arch DeepSets --seed 1 --agnostic          # no skill input in the shot head
    python scripts/04_train.py --arch SetTransformer --frac 0.25             # learning curve
    python scripts/04_train.py --arch SetTransformer --label-shots 4 --out results/followup
    python scripts/04_train.py --arch SetTransformer --fold 2 --rollout-win --out results/followup
"""
import argparse

from pooladvice.training import train

p = argparse.ArgumentParser()
p.add_argument("--arch", default="SetTransformer", choices=["MLP", "DeepSets", "SetTransformer", "CNN"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--agnostic", action="store_true", help="shot head without the skill input")
p.add_argument("--frac", type=float, default=1.0, help="share of training games")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--device", default=None, help="cpu, mps or cuda (default: mps if available)")
p.add_argument("--label-shots", type=int, default=16, help="executions behind each training label (4, 8 or 16)")
p.add_argument("--continuous-skill", action="store_true", help="skill given as noise parameters")
p.add_argument("--rollout-win", action="store_true", help="train the win head on rollout win rates")
p.add_argument("--fold", type=int, default=None, help="5-fold CV by game: test on fold k")
p.add_argument("--out", default="results")
a = p.parse_args()

train(a.arch, a.seed, not a.agnostic, a.frac, a.epochs, a.device, a.label_shots, a.continuous_skill,
      a.rollout_win, a.fold, out=a.out)
