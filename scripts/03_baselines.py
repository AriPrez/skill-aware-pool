"""Non-deep baselines on the fixed split.

- geometric heuristic: easiest ball-pocket pair at the speed that works best on the training set
- logistic regression on candidate features x skill (shot success) and on a game summary (win)
-> results/heuristic.json, results/preds/LogReg.npz, results/preds/BaseRate.npz
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from pooladvice import dataset as ds

torch.set_num_threads(2)
D, _ = ds.load()
tr, te = np.where(D["split"] == "train")[0], np.where(D["split"] == "test")[0]
os.makedirs("results/preds", exist_ok=True)

# heuristic speed
lab = D["labels"][tr]
has = D["mask"][tr, 0]
speed_succ = [float(np.nanmean(lab[has, :, s])) for s in range(3)]
best_speed = int(np.argmax(speed_succ))
with open("results/heuristic.json", "w") as f:
    json.dump(dict(speed_succ=speed_succ, best_speed=best_speed), f)
print("success by speed on train:", np.round(speed_succ, 3), "-> speed", best_speed)


def cand_X(idx):
    """(n,3,24,F): candidate features, skill one-hot and skill-specific copies of the features."""
    cf = ds.cand_feats(D["balls"][idx], D["cands"][idx])
    X = []
    for k in range(3):
        sk = np.zeros((len(idx), 24, 3), np.float32)
        sk[..., k] = 1
        X.append(np.concatenate([cf, sk, cf * (k == 0), cf * (k == 1), cf * (k == 2)], -1))
    return np.stack(X, 1)


def fit(X, y, mask=None, l2=1e-4, iters=300):
    """Logistic regression with soft labels (L-BFGS)."""
    lin = torch.nn.Linear(X.shape[-1], 1)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=iters, line_search_fn="strong_wolfe")
    m = torch.ones_like(y) if mask is None else mask

    def closure():
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y, reduction="none") * m).sum() / m.sum()
        loss = loss + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin


# shot success
torch.manual_seed(0)
Ytr = torch.tensor(np.nan_to_num(D["labels"][tr]))
Mtr = torch.tensor(D["mask"][tr]).float()[:, None].expand_as(Ytr)
lin = fit(torch.tensor(cand_X(tr)), Ytr, Mtr)
with torch.no_grad():
    cand_lr = torch.sigmoid(lin(torch.tensor(cand_X(te))).squeeze(-1)).numpy()

# win
S = ds.state_summary(D)
lw = fit(torch.tensor(S[tr]), torch.tensor(D["win"][tr]), iters=500)
with torch.no_grad():
    win_lr = torch.sigmoid(lw(torch.tensor(S[te])).squeeze(-1)).numpy()

np.savez("results/preds/LogReg.npz", win=win_lr, cand=cand_lr, test_idx=te)
np.savez("results/preds/BaseRate.npz", win=np.full(len(te), D["win"][tr].mean()),
         cand=np.full_like(cand_lr, np.nan), test_idx=te)
print("baselines saved")
