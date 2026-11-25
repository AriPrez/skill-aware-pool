"""Win prediction for the cheap models, 5-fold cross-validation by game -> results/win_cv.json

Base rate, skill matchup only (smoothed win rate per skill pair) and logistic regression.
95% CI of the log-loss gain over the base rate by bootstrap over games.
"""
import json

import numpy as np
import torch

from pooladvice import dataset as ds

torch.set_num_threads(2)
D, _ = ds.load()
y = D["win"].astype(np.float64)
g = D["game"]
S = ds.state_summary(D).astype(np.float64)
pair = D["skill_self"] * 3 + D["skill_opp"]
fold = ds.game_folds(D)


def logloss(p, yy):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))


def fit_lr(X, yy, l2=1e-2):
    Xt, yt = torch.tensor(np.c_[X, np.ones(len(X))]), torch.tensor(yy)
    w = torch.zeros(Xt.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w, yt) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lambda Z: torch.sigmoid(torch.tensor(np.c_[Z, np.ones(len(Z))]) @ w).detach().numpy()


def boot_ci(d, games, n=2000, seed=0):
    ug = np.unique(games)
    idx = [np.where(games == u)[0] for u in ug]
    rng = np.random.default_rng(seed)
    v = [d[np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])].mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


P = {k: np.zeros(len(y)) for k in ["Base rate", "Skill matchup", "Logistic regression"]}
for k in range(5):
    te, tr = fold == k, fold != k
    base = y[tr].mean()
    P["Base rate"][te] = base
    cnt = np.bincount(pair[tr], minlength=9)
    wins = np.bincount(pair[tr], weights=y[tr], minlength=9)
    P["Skill matchup"][te] = ((wins + 2 * base) / (cnt + 2))[pair[te]]
    P["Logistic regression"][te] = fit_lr(S[tr], y[tr])(S[te])

L = {k: logloss(p, y) for k, p in P.items()}
out = dict(
    n_games=int(len(np.unique(g))), n_states=int(len(y)),
    logloss={k: float(v.mean()) for k, v in L.items()},
    brier={k: float(np.mean((p - y) ** 2)) for k, p in P.items()},
    gain_vs_base_ci={k: boot_ci(L["Base rate"] - v, g) for k, v in L.items() if k != "Base rate"},
)
with open("results/win_cv.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
