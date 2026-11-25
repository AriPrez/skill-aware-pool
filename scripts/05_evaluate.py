"""Metrics of the main runs on the test games -> results/metrics.json

Shot advice is scored with the 16 *fresh* executions of each test table, never with the
labels the search used to choose, so the search gets no unfair advantage.
"""
import glob
import json
import os

import numpy as np

from pooladvice import dataset as ds

SK = ["beginner", "intermediate", "expert"]
D, games = ds.load()
te = np.where(D["split"] == "test")[0]
lab, fr, mask = D["labels"][te], D["fresh"][te], D["mask"][te]
H = mask[:, 0]  # tables with at least one candidate
heur = json.load(open("results/heuristic.json"))
M = {}


def pick(scores):
    """(n,3,24) scores -> chosen candidate per table and skill (n,3)."""
    return np.where(mask[:, None, :], scores, -np.inf).argmax(-1)


def realised(idx):
    """Fresh success rate of the chosen shots (n,3)."""
    return np.take_along_axis(fr, idx[..., None], -1)[..., 0]


def search_pick():
    """Best candidate by the search labels; ties go to the easier shot."""
    return pick(np.nan_to_num(lab, nan=-1) - 1e-6 * np.arange(24))


def mse(a, b):
    m = mask[:, None, :].repeat(3, 1)
    return float(np.mean(((a - b) ** 2)[m]))


def paired(a, b):
    d = a - b
    return [float(d.mean()), float(d.std() / np.sqrt(len(d)))]


# ---------------------------------------------------------------- dataset
M["dataset"] = dict(
    states={s: int((D["split"] == s).sum()) for s in ["train", "val", "test"]},
    games={s: int(sum(g["split"] == s for g in games)) for s in ["train", "val", "test"]},
    total_states=int(len(D["win"])),
    frac_with_cand=float(D["mask"][:, 0].mean()),
    mean_cands=float(D["mask"].sum(1)[D["mask"][:, 0]].mean()),
)
wins, cnt = np.zeros((3, 3)), np.zeros((3, 3))
for g in games:
    a, b = SK.index(g["skills"][0]), SK.index(g["skills"][1])
    r0 = g["records"][0]
    wins[a, b] += r0["win"] if r0["shooter"] == 0 else 1 - r0["win"]
    cnt[a, b] += 1
M["matchup_p0_win"] = (wins / np.maximum(cnt, 1)).tolist()
M["matchup_counts"] = cnt.tolist()

# ---------------------------------------------------------------- predictions, grouped over seeds
preds = {}
for f in sorted(glob.glob("results/preds/*.npz")):
    z = np.load(f)
    assert (z["test_idx"] == te).all()
    preds[os.path.basename(f)[:-4]] = z
groups = {}
for name in preds:
    groups.setdefault(name.rsplit("_s", 1)[0] if "_s" in name else name, []).append(name)
models = [b for b, names in groups.items() if not np.isnan(preds[names[0]]["cand"]).all()]

# ---------------------------------------------------------------- shot advice
rows = {}  # realised success per table, for paired comparisons
A = {}
A["Random candidate"] = {SK[k]: [float(np.nanmean(np.where(mask, fr[:, k], np.nan)[H], 1).mean()), 0.0] for k in range(3)}
for name, idx in [("Geometric heuristic", np.full((len(te), 3), heur["best_speed"])),
                  ("Simulator search (16 exec.)", search_pick())]:
    rows[name] = realised(idx)[H]
    A[name] = {SK[k]: [float(rows[name][:, k].mean()), float(rows[name][:, k].std() / np.sqrt(H.sum()))] for k in range(3)}
per_seed = {}
for base in models:
    vals = []
    for n in groups[base]:
        rows[n] = realised(pick(preds[n]["cand"]))[H]
        vals.append(rows[n].mean(0))
    vals = np.array(vals)
    per_seed[base] = vals.tolist()
    A[base] = {SK[k]: [float(vals[:, k].mean()), float(vals[:, k].std(ddof=1) if len(vals) > 1 else 0.0)] for k in range(3)}
M["advice"] = A
M["advice_note"] = "search/heuristic: [mean, SE over tables]; models: [mean, SD over training seeds]"
M["advice_per_seed"] = per_seed
M["n_train"] = {b: json.load(open(f"results/preds/{groups[b][0]}.json"))["n_train"]
                for b in groups if os.path.exists(f"results/preds/{groups[b][0]}.json")}
M["vs_heuristic"] = {b: {SK[k]: [paired(rows[n][:, k], rows["Geometric heuristic"][:, k]) for n in groups[b]]
                         for k in range(3)} for b in models}

# how close predicted success rates are to the fresh executions (16-shot labels = noise floor)
pe = {"Simulator labels (16 exec.)": mse(np.nan_to_num(lab), np.nan_to_num(fr))}
for b in models:
    pe[b] = float(np.mean([mse(preds[n]["cand"], np.nan_to_num(fr)) for n in groups[b]]))
M["success_mse_vs_fresh"] = pe

# ---------------------------------------------------------------- does the best shot depend on skill?
best = search_pick()
X = np.zeros((3, 3))
for a in range(3):  # executing skill
    for b in range(3):  # skill the shot was chosen for
        X[a, b] = np.take_along_axis(fr[:, a], best[:, b: b + 1], -1)[H, 0].mean()
M["skill_matrix"] = dict(
    success=X.tolist(),
    frac_best_differs={f"{SK[a]}<-{SK[b]}": float((best[H, a] != best[H, b]).mean())
                       for a in range(3) for b in range(3) if a < b},
    frac_best_pair_differs={f"{SK[a]}<-{SK[b]}": float((best[H, a] // 3 != best[H, b] // 3).mean())
                            for a in range(3) for b in range(3) if a < b},
)

# skill-aware vs skill-agnostic shot head (same architecture, same seeds)
aw = {}
for b in models:
    agn = b.replace("_f", "_agn_f", 1)
    if "_agn" not in b and agn in groups:
        aw[b] = {SK[k]: [paired(rows[x][:, k], rows[y][:, k]) for x, y in zip(sorted(groups[b]), sorted(groups[agn]))]
                 for k in range(3)}
M["aware_vs_agnostic"] = aw

# ---------------------------------------------------------------- win prediction
y = D["win"][te]


def logloss(p, yy):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))


def ece(p, nb=10):
    bins = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[bins == i].mean() - y[bins == i].mean()) * (bins == i).mean()
                     for i in range(nb) if (bins == i).any()))


WM = {}
for b, names in groups.items():
    ms = [dict(logloss=float(logloss(preds[n]["win"], y).mean()),
               brier=float(np.mean((np.clip(preds[n]["win"], 1e-6, 1 - 1e-6) - y) ** 2)),
               ece=ece(np.clip(preds[n]["win"], 1e-6, 1 - 1e-6))) for n in names]
    WM[b] = {k: [float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms], ddof=1) if len(ms) > 1 else 0.0)]
             for k in ms[0]}
M["win"] = WM

# 95% CI of the log-loss gain over the base rate, bootstrap over test games
gte = D["game"][te]
ug = np.unique(gte)
gidx = [np.where(gte == g)[0] for g in ug]
rng = np.random.default_rng(0)
ci = {}
for b in WM:
    if b == "BaseRate":
        continue
    d = logloss(preds["BaseRate"]["win"], y) - logloss(np.mean([preds[n]["win"] for n in groups[b]], 0), y)
    bs = [d[np.concatenate([gidx[j] for j in rng.integers(0, len(ug), len(ug))])].mean() for _ in range(2000)]
    ci[b] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
M["win_gain_vs_base_ci"] = ci
M["n_test_games"] = int(len(ug))

with open("results/metrics.json", "w") as f:
    json.dump(M, f, indent=1)
print(json.dumps({k: M[k] for k in ["dataset", "advice", "win"]}, indent=1))
