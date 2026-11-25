"""Does the advice need the player's skill? -> results/skill_analysis.json

The Set Transformer's shot head is asked for the best shot assuming skill b, and that shot is
scored with the fresh executions of a player of skill a. The diagonal is skill-aware advice.
"""
import json

import numpy as np

from pooladvice import dataset as ds

SK = ["beginner", "intermediate", "expert"]
D, _ = ds.load()
te = np.where(D["split"] == "test")[0]
lab, fr, mask = D["labels"][te], D["fresh"][te], D["mask"][te]
H = mask[:, 0]


def pick(scores):  # (n,24) -> (n,)
    return np.where(mask, scores, -np.inf).argmax(-1)


def realised(a, idx):  # fresh success of shot idx played at skill a
    return np.take_along_axis(fr[:, a], idx[:, None], -1)[:, 0]


best = np.stack([pick(np.nan_to_num(lab[:, k], nan=-1) - 1e-6 * np.arange(24)) for k in range(3)], 1)
subsets = {"all": H, "skill_sensitive": H & (best[:, 0] != best[:, 2])}  # beginner and expert optimum differ

ST = [np.load(f"results/preds/SetTransformer_f1.0_s{s}.npz")["cand"] for s in range(3)]
AG = [np.load(f"results/preds/SetTransformer_agn_f1.0_s{s}.npz")["cand"] for s in range(3)]

out = {"n": {k: int(v.sum()) for k, v in subsets.items()}}
for name, S in subsets.items():
    succ, loss, loss_se = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    for a in range(3):  # executing skill
        own = [realised(a, pick(p[:, a]))[S] for p in ST]
        for b in range(3):  # assumed skill
            r = [realised(a, pick(p[:, b]))[S] for p in ST]
            d = [o - x for o, x in zip(own, r)]
            succ[a, b] = np.mean([x.mean() for x in r])
            loss[a, b] = np.mean([x.mean() for x in d])
            loss_se[a, b] = np.mean([x.std() / np.sqrt(len(x)) for x in d])
    agn = []
    for a in range(3):
        d = [realised(a, pick(p[:, a]))[S] - realised(a, pick(g[:, a]))[S] for p, g in zip(ST, AG)]
        agn.append([float(np.mean([x.mean() for x in d])), float(np.mean([x.std() / np.sqrt(len(x)) for x in d]))])
    out[name] = dict(success=succ.tolist(), loss_vs_aware=loss.tolist(), loss_se=loss_se.tolist(),
                     aware_minus_agnostic=dict(zip(SK, agn)))

# how often the advice changes with the skill (model picks, mean over seeds)
picks = [np.stack([pick(p[:, k]) for k in range(3)], 1)[H] for p in ST]
out["frac_advice_differs"] = {f"{SK[a]}-{SK[b]}": float(np.mean([(x[:, a] != x[:, b]).mean() for x in picks]))
                              for a in range(3) for b in range(3) if a < b}
out["frac_pair_differs"] = {f"{SK[a]}-{SK[b]}": float(np.mean([(x[:, a] // 3 != x[:, b] // 3).mean() for x in picks]))
                            for a in range(3) for b in range(3) if a < b}
with open("results/skill_analysis.json", "w") as f:
    json.dump(out, f, indent=1)

np.set_printoptions(precision=1, suppress=True)
print("success (%), row = shooter, column = skill the advice was computed for")
print(100 * np.array(out["all"]["success"]))
print("advice differs between skills:", out["frac_advice_differs"])
