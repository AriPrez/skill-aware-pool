"""Success labels on the test tables for four skill levels the models never saw.
Two independent halves of 12 executions: the search picks with one, advice is scored with the other.
-> results/followup/skill_labels.jsonl

    python scripts/11_unseen_skill_labels.py [n_workers]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

OUT = "results/followup/skill_labels.jsonl"
HALF = 12
_recs = None


def all_records():
    from pooladvice import dataset as ds
    _, games = ds.load()
    return [r for g in games for r in g["records"]]


def init():
    global _recs
    from pooladvice import sim
    sim.SKILLS.update(sim.UNSEEN_SKILLS)
    _recs = all_records()


def work(j):
    from pooladvice import sim
    r = _recs[j]
    table = sim.table_from_balls(r["balls"])
    cands = sim.list_candidates(table, sim.legal_targets(table, sim.groups_from_record(r)[0]))
    rng = np.random.default_rng(777 + j)
    out = dict(j=j)
    for lv in sim.UNSEEN_SKILLS:
        out[lv] = [sim.search(table, cands, lv, HALF, rng, retries=3).tolist(),
                   sim.search(table, cands, lv, HALF, rng, retries=3).tolist()]
    return out


if __name__ == "__main__":
    os.makedirs("results/followup", exist_ok=True)
    recs = all_records()
    test = [i for i, r in enumerate(recs) if r["split"] == "test" and r["n_cand"] > 0]
    done = {json.loads(line)["j"] for line in open(OUT)} if os.path.exists(OUT) else set()
    todo = [j for j in test if j not in done]
    print(len(todo), "test tables", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2, initializer=init) as p, open(OUT, "a") as f:
        for i, r in enumerate(p.imap_unordered(work, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
