"""Win prediction on the 32 test games: temperature scaling and the skill matchup -> results/calibration.json

Temperature scaling: one temperature per network and seed, fitted on the validation games by
minimising the log loss of the win head, then applied to the test games.
Skill matchup: smoothed win rate of each (shooter skill, opponent skill) pair on the training games,
the same estimator as in 07_win_cv.py.
"""
import json

import numpy as np
import torch

from pooladvice import dataset as ds
from pooladvice.models import load_model

torch.set_num_threads(2)
D, _ = ds.load()
y = D["win"].astype(np.float64)
idx = {s: np.where(D["split"] == s)[0] for s in ["train", "val", "test"]}


def logloss(p, yy):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-(yy * np.log(p) + (1 - yy) * np.log(1 - p))))


def win_logits(model, split, img):
    """Win-head logits on one split (no mirroring; same inputs as training.build)."""
    i = idx[split]
    b, c = D["balls"][i], D["cands"][i]
    S = dict(balls=ds.ball_feats(b), cand=ds.cand_feats(b, c), ctx=ds.context(D, i))
    if img:
        S["img"] = ds.render(b)
    with torch.no_grad():
        w, _ = model(torch.tensor(S["balls"]), torch.tensor(S["ctx"]), torch.tensor(S["cand"]),
                     torch.eye(3)[0].expand(len(S["balls"]), 3),
                     torch.tensor(S["img"]) if img else None)
    return w.double().numpy()


def fit_temperature(z, yy):
    t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # log temperature
    zt, yt = torch.tensor(z), torch.tensor(yy)
    opt = torch.optim.LBFGS([t], max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(zt / t.exp(), yt)
        loss.backward()
        return loss.detach()

    opt.step(closure)
    return float(t.detach().exp())


out = {"n_test_games": int(len(np.unique(D["game"][idx["test"]])))}

# ---------------------------------------------------------------- skill matchup on the test games
pair = D["skill_self"] * 3 + D["skill_opp"]
tr, te = idx["train"], idx["test"]
base = y[tr].mean()
wins = np.bincount(pair[tr], weights=y[tr], minlength=9)
cnt = np.bincount(pair[tr], minlength=9)
out["Skill matchup"] = logloss(((wins + 2 * base) / (cnt + 2))[pair[te]], y[te])
out["Base rate"] = logloss(np.full(len(te), base), y[te])

# ---------------------------------------------------------------- temperature scaling
for arch in ["MLP", "DeepSets", "SetTransformer", "CNN"]:
    raw, cal, temps = [], [], []
    for seed in range(3):
        m = load_model(f"results/models/{arch}_f1.0_s{seed}.pt", arch)
        zv, zt = win_logits(m, "val", arch == "CNN"), win_logits(m, "test", arch == "CNN")
        T = fit_temperature(zv, y[idx["val"]])
        temps.append(T)
        raw.append(logloss(1 / (1 + np.exp(-zt)), y[te]))
        cal.append(logloss(1 / (1 + np.exp(-zt / T)), y[te]))
    out[arch] = dict(logloss=float(np.mean(raw)), logloss_temp_scaled=float(np.mean(cal)),
                     temperature=[float(t) for t in temps])
    print(arch, out[arch])

print({k: out[k] for k in ["n_test_games", "Base rate", "Skill matchup"]})
json.dump(out, open("results/calibration.json", "w"), indent=1)
