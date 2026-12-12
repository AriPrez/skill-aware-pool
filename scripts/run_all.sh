#!/bin/bash
# Every experiment behind the poster, in order. Run from the repository root.
# About five days of compute on a laptop; each step can also be run on its own.
set -e
PY=${PY:-python}

$PY scripts/01_pilot_noise.py
$PY scripts/02_generate_games.py 325
$PY scripts/03_baselines.py

# main runs: 4 architectures x 3 seeds, skill-agnostic ablations, learning curve
for s in 0 1 2; do
  for a in MLP DeepSets SetTransformer CNN; do $PY scripts/04_train.py --arch $a --seed $s; done
  for a in DeepSets SetTransformer; do $PY scripts/04_train.py --arch $a --seed $s --agnostic; done
  for f in 0.1 0.25 0.5; do $PY scripts/04_train.py --arch SetTransformer --seed $s --frac $f; done
done

$PY scripts/05_evaluate.py
$PY scripts/06_skill_analysis.py
$PY scripts/07_win_cv.py
$PY scripts/08_speed.py

# follow-up simulations (use the Set Transformer seed 0)
$PY scripts/09_full_games.py
$PY scripts/10_rollouts.py
$PY scripts/11_unseen_skill_labels.py

# follow-up runs
F="--out results/followup"
for s in 0 1 2; do
  $PY scripts/04_train.py --arch SetTransformer --seed $s --label-shots 4 $F
  $PY scripts/04_train.py --arch SetTransformer --seed $s --label-shots 8 $F
  $PY scripts/04_train.py --arch SetTransformer --seed $s --continuous-skill $F
  for k in 0 1 2 3 4; do
    $PY scripts/04_train.py --arch SetTransformer --seed $s --fold $k $F
    $PY scripts/04_train.py --arch SetTransformer --seed $s --fold $k --rollout-win $F
  done
done
for s in 3 4; do
  for a in DeepSets SetTransformer; do $PY scripts/04_train.py --arch $a --seed $s $F; done
done
$PY scripts/12_followup_summary.py
$PY scripts/14_calibration.py

$PY scripts/13_figures.py
