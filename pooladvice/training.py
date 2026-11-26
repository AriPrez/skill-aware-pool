"""Train one model and save its test predictions."""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as ds
from .models import ARCHS
from .sim import SKILL_NAMES, SKILLS, UNSEEN_SKILLS


def run_name(arch, seed, skill_aware=True, frac=1.0, label_shots=16, continuous_skill=False,
             rollout_win=False, fold=None):
    name = arch + ("" if skill_aware else "_agn") + ("_cont" if continuous_skill else "")
    name += ("_winroll" if rollout_win else "") + ("" if fold is None else f"_fold{fold}")
    name += "" if label_shots == 16 else f"_L{label_shots}"
    return f"{name}_f{frac}_s{seed}"


def make_split(D, fold):
    """Fold k of the 5-fold CV by game is the test set; 1/9 of the other games is validation."""
    f = ds.game_folds(D)
    fold_of = dict(zip(D["game"], f))
    rest = np.array([g for g in np.unique(D["game"]) if fold_of[g] != fold])
    val_games = np.random.default_rng(1).choice(rest, len(rest) // 9, replace=False)
    split = np.where(f == fold, "test", "train").astype("<U5")
    split[np.isin(D["game"], val_games)] = "val"
    return split


def rollout_win_rates(path, n):
    """Mean result of the Monte-Carlo rollouts of every table."""
    roll = np.full(n, np.nan)
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            roll[r["j"]] = np.nanmean([np.nan if w is None else w for w in r["wins"]])
    assert not np.isnan(roll).any(), "missing rollouts"
    return roll


def subsample_labels(D, shots, seed):
    """Labels as if each had come from `shots` executions instead of 16 (test labels untouched)."""
    lab = D["labels"]
    ok = ~np.isnan(lab)
    k16 = np.rint(np.nan_to_num(lab) * 16).astype(int)
    sub = np.random.default_rng(100 + seed).hypergeometric(np.maximum(k16, 0), 16 - k16, shots) / shots
    out = np.where(ok, sub, np.nan).astype(np.float32)
    test = D["split"] == "test"
    out[test] = lab[test]
    return out


def build(D, idx, fx=False, fy=False, img=False):
    b, c = ds.mirror(D["balls"][idx], D["cands"][idx], fx, fy)
    out = dict(
        balls=ds.ball_feats(b), cand=ds.cand_feats(b, c), mask=D["mask"][idx].astype(np.float32),
        labels=np.nan_to_num(D["labels"][idx]), fresh=np.nan_to_num(D["fresh"][idx]),
        ctx=ds.context(D, idx), win=D["win"][idx],
    )
    if img:
        out["img"] = ds.render(b)
    return out


def train(arch="SetTransformer", seed=0, skill_aware=True, frac=1.0, epochs=40, device=None,
          label_shots=16, continuous_skill=False, rollout_win=False, fold=None,
          data="data/games", rollouts="results/followup/rollouts.jsonl", out="results"):
    """Train with mirror augmentation, keep the epoch with the best validation loss,
    and write {out}/preds/<name>.npz (+ .json) and {out}/models/<name>.pt.

    frac: share of training games used.  label_shots: executions behind each training label.
    continuous_skill: skill given as noise parameters instead of one-hot.
    rollout_win: train the win head on rollout win rates instead of game outcomes.
    fold: 5-fold CV by game instead of the fixed train/val/test split.
    """
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    torch.set_num_threads(2)

    D, _ = ds.load(data)
    if fold is not None:
        D["split"] = make_split(D, fold)
    if rollout_win:  # the test set keeps the real outcome
        roll = rollout_win_rates(rollouts, len(D["win"]))
        D["win"] = np.where(D["split"] == "test", D["win"], roll).astype(np.float32)
    if label_shots < 16:
        D["labels"] = subsample_labels(D, label_shots, seed)

    split = D["split"]
    tr = np.where(split == "train")[0]
    if frac < 1:
        games = np.unique(D["game"][tr])
        keep = np.random.default_rng(1234).choice(games, int(round(len(games) * frac)), replace=False)
        tr = tr[np.isin(D["game"][tr], keep)]
    va, te = np.where(split == "val")[0], np.where(split == "test")[0]
    img = arch == "CNN"
    parts = [build(D, tr, fx, fy, img) for fx in (0, 1) for fy in (0, 1)]
    TR = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    VA, TE = build(D, va, img=img), build(D, te, img=img)

    if continuous_skill:
        skills = torch.tensor(np.stack([ds.skill_code(SKILLS[s]) for s in SKILL_NAMES]), device=dev)
    else:
        skills = torch.eye(3, device=dev)

    def batches(S, bs, shuffle):
        n = S["balls"].shape[0]
        order = np.random.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, bs):
            j = order[i: i + bs]
            yield {k: torch.as_tensor(v[j], device=dev) for k, v in S.items()}

    def forward(B):
        """Win logits and shot logits for each of the 3 skills (B,3,24)."""
        n = B["balls"].shape[0]
        wins, shots = [], []
        for k in range(3):
            w, c = model(B["balls"], B["ctx"], B["cand"], skills[k].expand(n, 3), B.get("img"))
            wins.append(w)
            shots.append(c)
        return wins[0], torch.stack(shots, 1)

    def losses(w, c, B):
        lw = F.binary_cross_entropy_with_logits(w, B["win"])
        m = B["mask"][:, None].expand_as(c)
        lc = F.binary_cross_entropy_with_logits(c, B["labels"], reduction="none")
        return lw, (lc * m).sum() / m.sum().clamp(min=1)

    model = ARCHS[arch](skill_aware=skill_aware).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(TR["balls"].shape[0] / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    best, best_state, hist = 1e9, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run, n_seen = np.zeros(2), 0
        for B in batches(TR, 256, True):
            lw, lc = losses(*forward(B), B)
            opt.zero_grad()
            (lw + lc).backward()
            opt.step()
            sched.step()
            k = B["balls"].shape[0]
            run += [lw.item() * k, lc.item() * k]
            n_seen += k
        tl = run / n_seen
        model.eval()
        with torch.no_grad():
            tot, n = np.zeros(2), 0
            for B in batches(VA, 1024, False):
                lw, lc = losses(*forward(B), B)
                k = B["balls"].shape[0]
                tot += [lw.item() * k, lc.item() * k]
                n += k
            vl = tot / n
        hist.append(dict(epoch=ep, train_win=tl[0], train_cand=tl[1], val_win=vl[0], val_cand=vl[1]))
        if vl.sum() < best:
            best = vl.sum()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    extra = {}
    with torch.no_grad():
        W_, C_ = [], []
        for B in batches(TE, 1024, False):
            w, c = forward(B)
            W_.append(torch.sigmoid(w).cpu().numpy())
            C_.append(torch.sigmoid(c).cpu().numpy())
        if continuous_skill:  # shot predictions for skill levels never seen in training
            for lv, prm in UNSEEN_SKILLS.items():
                v = torch.tensor(ds.skill_code(prm), device=dev)
                outs = []
                for B in batches(TE, 1024, False):
                    n = B["balls"].shape[0]
                    _, c = model(B["balls"], B["ctx"], B["cand"], v.expand(n, 3), B.get("img"))
                    outs.append(torch.sigmoid(c).cpu().numpy())
                extra["new_" + lv] = np.concatenate(outs)

    name = run_name(arch, seed, skill_aware, frac, label_shots, continuous_skill, rollout_win, fold)
    os.makedirs(f"{out}/preds", exist_ok=True)
    os.makedirs(f"{out}/models", exist_ok=True)
    np.savez(f"{out}/preds/{name}.npz", win=np.concatenate(W_), cand=np.concatenate(C_), test_idx=te, **extra)
    torch.save(model.state_dict(), f"{out}/models/{name}.pt")
    info = dict(tag=name, hist=hist, train_time=time.time() - t0, n_train=len(tr),
                n_params=sum(p.numel() for p in model.parameters()))
    with open(f"{out}/preds/{name}.json", "w") as fh:
        json.dump(info, fh)
    print(name, f"done in {time.time() - t0:.0f}s, best val loss {best:.4f}")
    return model, info
