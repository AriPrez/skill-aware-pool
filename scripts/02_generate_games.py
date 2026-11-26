"""Simulate and label the dataset: one pickle per game in data/games/.

    python scripts/02_generate_games.py 325        # ~2 h on 8 cores (~20 CPU hours)

Game g is played between the skill pair g % 9 with seed 10000 + g. Games ending in 0 are
test games (they also get a second, independent set of labels), games ending in 1 are validation.
Already generated games are skipped, so the script can be stopped and restarted.
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

OUT = "data/games"


def split_of(g):
    return "test" if g % 10 == 0 else ("val" if g % 10 == 1 else "train")


def work(g):
    from pooladvice import sim
    path = f"{OUT}/game_{g:05d}.pkl"
    if os.path.exists(path):
        return g, -1, 0.0
    pairs = [(a, b) for a in sim.SKILL_NAMES for b in sim.SKILL_NAMES]
    skills = list(pairs[g % 9])
    t = time.time()
    try:
        recs = sim.generate_game(g, skills, np.random.default_rng(10_000 + g), n_exec=16,
                                 n_fresh=16 if split_of(g) == "test" else 0)
    except Exception as e:
        print(f"game {g} failed: {e}")
        recs = None
    if recs is None:
        return g, 0, time.time() - t
    with open(path, "wb") as f:
        pickle.dump(dict(game=g, skills=skills, split=split_of(g), records=recs), f)
    return g, len(recs), time.time() - t


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n_games = int(sys.argv[1])
    t0, total = time.time(), 0
    with Pool(int(os.environ.get("NPROC", 8)), maxtasksperchild=50) as p:
        for g, n, dt in p.imap_unordered(work, range(n_games)):
            total += max(n, 0)
            print(f"[{time.time() - t0:6.0f}s] game {g}: {n} tables ({dt:.0f}s), total {total}", flush=True)
