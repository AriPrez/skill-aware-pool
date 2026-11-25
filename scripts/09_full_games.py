"""Full games between two players of the same skill: one follows the Set Transformer,
the other the geometric heuristic. Each seed is played twice with the sides swapped.
-> results/followup/full_games.jsonl (one line per game; restartable)

    python scripts/09_full_games.py [n_workers]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

OUT = "results/followup/full_games.jsonl"
N_PAIRS = 150
SKILLS = ["beginner", "intermediate", "expert"]
_net = None


def init():
    global _net
    from pooladvice.policies import NetworkAdvice
    _net = NetworkAdvice()


def work(task):
    from pooladvice import sim
    from pooladvice.policies import Heuristic
    skill, i, swap = task
    heur = Heuristic(json.load(open("results/heuristic.json"))["best_speed"])
    pols = [heur, _net] if swap else [_net, heur]
    t = time.time()
    winner, n = sim.new_game([skill, skill], pols, np.random.default_rng(1_000_000 + i), retries=3)
    net_won = None if winner is None else int(winner == (1 if swap else 0))
    return dict(skill=skill, i=i, swap=swap, net_won=net_won, shots=n, sec=round(time.time() - t, 2))


if __name__ == "__main__":
    os.makedirs("results/followup", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            d = json.loads(line)
            done.add((d["skill"], d["i"], d["swap"]))
    tasks = [(s, i, w) for s in SKILLS for i in range(N_PAIRS) for w in (0, 1) if (s, i, w) not in done]
    print(len(tasks), "games to play", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3, initializer=init) as p, open(OUT, "a") as f:
        for j, r in enumerate(p.imap(work, tasks, chunksize=4)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if j % 100 == 0:
                print(j, r, flush=True)
