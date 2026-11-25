"""Monte-Carlo win labels: from every table of the dataset, play the rest of the game 16 times
(both players follow the Set Transformer for their own skill).
-> results/followup/rollouts.jsonl (one line per table; restartable, ~1 day on 5 cores)

    python scripts/10_rollouts.py [n_workers]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

OUT = "results/followup/rollouts.jsonl"
K = 16
_net = _recs = None


def all_records():
    from pooladvice import dataset as ds
    _, games = ds.load()
    return [r for g in games for r in g["records"]]


def init():
    global _net, _recs
    from pooladvice.policies import NetworkAdvice
    _net = NetworkAdvice()
    _recs = all_records()


def work(j):
    from pooladvice import sim
    r = _recs[j]
    skills = [sim.SKILL_NAMES[r["skill_self"]], sim.SKILL_NAMES[r["skill_opp"]]]
    wins, lens = [], []
    t = time.time()
    for k in range(K):
        table = sim.table_from_balls(r["balls"])
        w, n = sim.play(table, sim.groups_from_record(r), 0, False, skills, [_net, _net],
                        np.random.default_rng(j * 1000 + k), retries=3)
        wins.append(None if w is None else int(w == 0))
        lens.append(n)
    return dict(j=j, game=int(r["game"]), shot=int(r["shot"]), wins=wins, lens=lens, sec=round(time.time() - t, 1))


if __name__ == "__main__":
    os.makedirs("results/followup", exist_ok=True)
    n = len(all_records())
    done = {json.loads(line)["j"] for line in open(OUT)} if os.path.exists(OUT) else set()
    todo = [j for j in np.random.default_rng(0).permutation(n).tolist() if j not in done]
    print(len(todo), "tables to roll out", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, initializer=init) as p, open(OUT, "a") as f:
        for i, r in enumerate(p.imap_unordered(work, todo, chunksize=2)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, r["j"], r["sec"], flush=True)
