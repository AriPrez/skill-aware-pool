"""Pick the aim noise of the three skill levels: best-shot success as a function of aim noise.
-> results/pilot_noise.json"""
import json
import time
from multiprocessing import Pool

import numpy as np

GRID = [0.12, 0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0]


def random_tables(n, seed):
    """Tables after a break with a random number of balls removed and the cue ball anywhere."""
    from pooladvice import sim
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        table, _ = sim.break_shot(rng)
        k = rng.integers(0, 12)
        for bid in rng.permutation(sim.SOLIDS + sim.STRIPES)[:k]:
            table.balls[bid].state.s = 4
        while True:
            xy = rng.uniform([0.06, 0.06], [sim.W - 0.06, sim.L - 0.06])
            if sim.free_spot(table, xy):
                break
        sim.place_cue(table, xy)
        c = sim.list_candidates(table, sim.legal_targets(table, None))
        if c:
            out.append((table, c))
    return out


def run(args):
    sd, seed = args
    from pooladvice import sim
    tables = random_tables(24, 123)  # same tables for every noise level
    sim.SKILLS["x"] = (sd, 0.10 * sd / 1.5 + 0.02, 0.10 * sd / 1.5 + 0.01)
    rng = np.random.default_rng(seed)
    best, mean = [], []
    for table, c in tables:
        r = sim.search(table, c, "x", 16, rng)
        best.append(r.max())
        mean.append(r.mean())
    return sd, float(np.mean(best)), float(np.mean(mean))


if __name__ == "__main__":
    t = time.time()
    with Pool(10) as p:
        res = p.map(run, [(sd, i) for i, sd in enumerate(GRID)])
    for r in res:
        print("aim sd %.2f  best shot %.3f  average shot %.3f" % r)
    with open("results/pilot_noise.json", "w") as f:
        json.dump(res, f)
    print(f"{time.time() - t:.0f}s")
