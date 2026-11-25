"""Time per table on one CPU thread: networks (features included) vs simulator search.
-> results/speed.json"""
import json
import time

import numpy as np
import torch

from pooladvice import dataset as ds
from pooladvice import sim
from pooladvice.models import ARCHS, load_model

torch.set_num_threads(1)
D, _ = ds.load()
te = np.where((D["split"] == "test") & D["mask"][:, 0])[0][:200]
eye = torch.eye(3)
out = {}
for arch in ARCHS:
    m = load_model(f"results/models/{arch}_f1.0_s0.pt", arch)
    ts = []
    with torch.no_grad():
        for j, i in enumerate(te):
            t = time.perf_counter()
            b, c = D["balls"][i: i + 1], D["cands"][i: i + 1]
            img = torch.tensor(ds.render(b)) if arch == "CNN" else None
            ctx = torch.zeros(1, 8)
            ctx[0, D["skill_self"][i]] = 1
            ctx[0, 3 + D["skill_opp"][i]] = 1
            m(torch.tensor(ds.ball_feats(b)), ctx, torch.tensor(ds.cand_feats(b, c)), eye[D["skill_self"][i]][None], img)
            if j >= 10:  # skip warm-up
                ts.append(time.perf_counter() - t)
    out[arch] = 1000 * float(np.median(ts))
    print(f"{arch:15s} {out[arch]:.2f} ms")

# simulator search for one skill (16 executions x every candidate)
ts = []
rng = np.random.default_rng(0)
for i in te[:25]:
    table = sim.table_from_balls(D["balls"][i])
    t = time.perf_counter()
    cands = sim.list_candidates(table, sim.legal_targets(table, None))
    if cands:
        sim.search(table, cands, "intermediate", 16, rng)
        ts.append((time.perf_counter() - t, len(cands)))
arr = np.array(ts)
out["search_one_skill_ms"] = 1000 * float(np.median(arr[:, 0]))
out["search_mean_cands"] = float(arr[:, 1].mean())
print(f"search, one skill: {out['search_one_skill_ms']:.0f} ms")
with open("results/speed.json", "w") as f:
    json.dump(out, f, indent=1)
