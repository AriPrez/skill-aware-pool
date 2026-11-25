"""Summarise the follow-up experiments -> results/followup/summary.json

1. full games won by the Set Transformer against the heuristic
2. win prediction with rollout labels (logistic regression, then the Set Transformer win head)
3. label noise: training labels from 4 or 8 executions instead of 16
4. five training seeds for the Set Transformer and DeepSets
5. advice for skill levels never seen in training
"""
import glob
import json

import numpy as np
import torch

from pooladvice import dataset as ds

F = "results/followup"
OUT = {}


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def boot_games(d, games, n=2000, seed=0):
    """Mean of d with a 95% CI from resampling whole games."""
    ug = np.unique(games)
    idx = [np.where(games == u)[0] for u in ug]
    rng = np.random.default_rng(seed)
    s = [d[np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])].mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def fmt(ci):
    return f"{ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]"


def fit_lr(X, t, l2=1e-2):
    Xt, tt = torch.tensor(np.c_[X, np.ones(len(X))]), torch.tensor(t)
    w = torch.zeros(Xt.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w, tt) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lambda Z: torch.sigmoid(torch.tensor(np.c_[Z, np.ones(len(Z))]) @ w).detach().numpy()


def load_rollouts(n):
    W = np.full((n, 16), np.nan)
    for line in open(f"{F}/rollouts.jsonl"):
        r = json.loads(line)
        W[r["j"]] = [np.nan if w is None else w for w in r["wins"]]
    return W


def realised(scores, fr, mask):
    """Fresh success of the chosen shot, tables with candidates only (n,3)."""
    s = np.where(mask[:, None, :], scores, -np.inf).argmax(-1)
    return np.take_along_axis(fr, s[..., None], -1)[..., 0][mask[:, 0]]


# ---------------------------------------------------------------- 1. full games
def full_games():
    rows = [json.loads(line) for line in open(f"{F}/full_games.jsonl")]
    res = {}
    for skill in ["beginner", "intermediate", "expert"]:
        rr = [r for r in rows if r["skill"] == skill and r["net_won"] is not None]
        pairs = {}
        for r in rr:
            pairs.setdefault(r["i"], []).append(r["net_won"])
        pv = [np.mean(v) for v in pairs.values() if len(v) == 2]  # complete pairs only
        res[skill] = dict(games=len(rr), pairs=len(pv), net_win=boot(pv))
        m, lo, hi = (100 * v for v in res[skill]["net_win"])
        print(f"  {skill:12s} {len(pv)} pairs   Set Transformer wins {m:.1f} % [{lo:.1f}, {hi:.1f}]")
    OUT["full_games"] = res


# ---------------------------------------------------------------- 2a. rollout labels, logistic regression
def rollouts_lr(D):
    W = load_rollouts(len(D["win"]))
    y, g = D["win"].astype(float), D["game"]
    A, B = W[:, :8], W[:, 8:]  # train on half the rollouts, score on the other half
    pA = np.nanmean(A, 1)
    ok = ~np.isnan(pA) & ~np.isnan(np.nanmean(B, 1))
    y, g, pA, B = y[ok], g[ok], pA[ok], B[ok]
    S = ds.state_summary(D)[ok].astype(float)
    fold = ds.game_folds(dict(game=g))
    P = {k: np.zeros(len(y)) for k in ["base rate", "LR on outcomes", "LR on rollouts"]}
    for k in range(5):
        te, tr = fold == k, fold != k
        P["base rate"][te] = y[tr].mean()
        P["LR on outcomes"][te] = fit_lr(S[tr], y[tr])(S[te])
        P["LR on rollouts"][te] = fit_lr(S[tr], pA[tr])(S[te])
    res = {}
    for name, p in P.items():
        lo = logloss(p, y)
        res[name] = dict(ll_outcome=float(lo.mean()), gain_vs_base=boot_games(logloss(P["base rate"], y) - lo, g))
        print(f"  {name:16s} log loss {lo.mean():.4f}")
    d = logloss(P["LR on outcomes"], y) - logloss(P["LR on rollouts"], y)
    res["paired gain, rollouts over outcomes"] = boot_games(d, g)
    print(f"  paired gain of rollout labels: {fmt(res['paired gain, rollouts over outcomes'])}")
    OUT["rollouts_lr"] = dict(n_states=int(ok.sum()), n_games=int(len(np.unique(g))), models=res)


# ---------------------------------------------------------------- 3. label noise
def label_noise(D):
    te = np.where(D["split"] == "test")[0]
    fr, mask = D["fresh"][te], D["mask"][te]
    res = {}
    for shots, pattern in [(16, "results/preds/SetTransformer_f1.0_s*.npz"),
                           (8, f"{F}/preds/SetTransformer_L8_f1.0_s*.npz"),
                           (4, f"{F}/preds/SetTransformer_L4_f1.0_s*.npz")]:
        r = np.array([realised(np.load(f)["cand"], fr, mask).mean(0) * 100 for f in sorted(glob.glob(pattern))])
        res[shots] = dict(seeds=len(r), per_skill=r.mean(0).round(2).tolist(), mean=float(r.mean()),
                          sd_over_seeds=float(r.mean(1).std()))
        print(f"  labels from {shots:2d} shots: success {r.mean(0).round(1)}, mean {r.mean():.2f}")
    OUT["label_noise"] = res


# ---------------------------------------------------------------- 4. five seeds
def seeds(D):
    te = np.where(D["split"] == "test")[0]
    fr, mask = D["fresh"][te], D["mask"][te]
    res = {}
    for a in ["SetTransformer", "DeepSets"]:
        fs = sorted(glob.glob(f"results/preds/{a}_f1.0_s*.npz")) + sorted(glob.glob(f"{F}/preds/{a}_f1.0_s*.npz"))
        r = np.array([realised(np.load(f)["cand"], fr, mask).mean() * 100 for f in fs])
        res[a] = dict(seeds=len(r), vals=r.round(2).tolist(), mean=float(r.mean()),
                      se=float(r.std(ddof=1) / np.sqrt(len(r))))
        print(f"  {a:15s} {len(r)} seeds: {r.round(2)}  mean {r.mean():.2f}")
    OUT["seeds"] = res


# ---------------------------------------------------------------- 5. unseen skill levels
def unseen_skills(D):
    rows = {}
    for line in open(f"{F}/skill_labels.jsonl"):
        r = json.loads(line)
        rows[r["j"]] = r
    te = np.where(D["split"] == "test")[0]
    has = D["mask"][te][:, 0]
    tsub = te[has]
    keep = np.array([j in rows for j in tsub])
    mask = D["mask"][tsub][keep]
    nearest = {"novice": (0, 0), "beg_int": (0, 1), "int_exp": (1, 2), "pro": (2, 2)}
    cont = sorted(glob.glob(f"{F}/preds/SetTransformer_cont_f1.0_s*.npz"))
    onehot = sorted(glob.glob("results/preds/SetTransformer_f1.0_s*.npz"))
    res = {}
    for lv in nearest:
        A = np.full((keep.sum(), 24), np.nan)
        B = np.full_like(A, np.nan)
        for i, j in enumerate(tsub[keep]):
            a, b = rows[j][lv]
            A[i, : len(a)], B[i, : len(b)] = a, b
        Bf = np.nan_to_num(B)

        def succ(scores):  # chosen with `scores`, scored on the second half
            s = np.where(mask, scores, -np.inf).argmax(-1)
            return Bf[np.arange(len(s)), s]

        out = dict(
            random=float(np.nanmean(np.where(mask, B, np.nan), 1).mean()),
            heuristic=float(succ(np.where(np.arange(24) == 0, 1.0, 0.0)[None].repeat(len(A), 0)).mean()),
            search=float(succ(np.nan_to_num(A, nan=-1) - 1e-6 * np.arange(24)).mean()),
        )
        lo, hi = nearest[lv]
        out["one-hot ST, nearest levels"] = float(np.mean(
            [succ((c[:, lo] + c[:, hi]) / 2).mean() for c in (np.load(f)["cand"][has][keep] for f in onehot)]))
        out["continuous ST"] = float(np.mean([succ(np.load(f)["new_" + lv][has][keep]).mean() for f in cont]))
        res[lv] = out
        print(f"  {lv:8s} " + "  ".join(f"{k} {100 * v:.1f}" for k, v in out.items()))
    fr, m = D["fresh"][te], D["mask"][te]
    res["continuous ST on trained levels"] = np.mean(
        [realised(np.load(f)["cand"], fr, m).mean(0) for f in cont], 0).tolist()
    OUT["unseen_skills"] = res


# ---------------------------------------------------------------- 2b. rollout labels, Set Transformer win head
def win_head_cv(D):
    n, y, g = len(D["win"]), D["win"].astype(float), D["game"]
    W = load_rollouts(n)
    fold = ds.game_folds(D)
    base = np.zeros(n)
    for k in range(5):
        base[fold == k] = y[fold != k].mean()
    preds = {}
    for label, key in [("outcome labels", ""), ("rollout labels", "_winroll")]:
        P = []
        for s in range(3):
            p = np.full(n, np.nan)
            for k in range(5):
                z = np.load(f"{F}/preds/SetTransformer{key}_fold{k}_f1.0_s{s}.npz")
                p[z["test_idx"]] = z["win"].ravel()
            P.append(p)
        preds[label] = P

    def ll_rollouts(p):  # against the 16 rollouts of each table
        return np.nanmean(np.stack([logloss(p, W[:, i]) for i in range(16)], 1), 1)

    res = {"n_states": n, "n_games": int(len(np.unique(g)))}
    lo_b, lr_b = logloss(base, y), ll_rollouts(base)
    print(f"  base rate: log loss {lo_b.mean():.4f}")
    lo_by = {}
    for label, P in preds.items():
        lo = np.mean([logloss(p, y) for p in P], 0)
        lr = np.mean([ll_rollouts(p) for p in P], 0)
        lo_by[label] = lo
        res[label] = dict(seeds=len(P), ll_outcome=float(lo.mean()), ll_rollouts=float(lr.mean()),
                          gain_outcome=boot_games(lo_b - lo, g), gain_rollouts=boot_games(lr_b - lr, g))
        print(f"  ST, {label:15s} log loss {lo.mean():.4f}")
    res["paired gain, rollouts over outcomes"] = boot_games(lo_by["outcome labels"] - lo_by["rollout labels"], g)
    print(f"  paired gain of rollout labels: {fmt(res['paired gain, rollouts over outcomes'])}")
    res["base_rate_ll"] = float(lo_b.mean())
    OUT["win_head_cv"] = res


if __name__ == "__main__":
    D, _ = ds.load()
    for title, fn in [("Full games", full_games), ("Rollout labels, logistic regression", rollouts_lr),
                      ("Label noise", label_noise), ("Seeds", seeds), ("Unseen skill levels", unseen_skills),
                      ("Rollout labels, Set Transformer win head", win_head_cv)]:
        print(f"\n== {title}")
        fn() if fn is full_games else fn(D)
    with open(f"{F}/summary.json", "w") as f:
        json.dump(OUT, f, indent=1)
