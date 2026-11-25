"""Load the generated games and turn them into network inputs."""
import glob
import pickle

import numpy as np

W, L = 0.9906, 1.9812  # table size (m)
POCKET_XY = np.array([[0.0, 0.0], [0.0, L / 2], [0.0, L], [W, 0.0], [W, L / 2], [W, L]], np.float32)
FLIP_X = np.array([3, 4, 5, 0, 1, 2])  # pocket index under a left-right mirror
FLIP_Y = np.array([2, 1, 0, 5, 4, 3])  # pocket index under a top-bottom mirror


def load(path="data/games"):
    """All games as one dict of arrays (one row per table), plus the raw game list.

    Keys: balls (N,16,4), cands (N,24,9), mask (N,24), labels and fresh (N,3,24),
    skill_self, skill_opp, bih, open, win, game, shot, choice, split.
    """
    games = []
    for f in sorted(glob.glob(f"{path}/game_*.pkl")):
        with open(f, "rb") as fh:
            games.append(pickle.load(fh))
    recs = []
    for g in games:
        for r in g["records"]:
            r["split"] = g["split"]
            recs.append(r)
    D = {k: np.stack([r[k] for r in recs]) for k in ["balls", "cands", "mask", "labels", "fresh"]}
    for k in ["skill_self", "skill_opp", "game", "shot", "choice", "split"]:
        D[k] = np.array([r[k] for r in recs])
    for k in ["bih", "open", "win"]:
        D[k] = np.array([r[k] for r in recs], np.float32)
    return D, games


def game_folds(D, k=5, seed=0):
    """Fold index of every row, assigned per game (5-fold CV by game)."""
    ug = np.unique(D["game"])
    fold = dict(zip(ug, np.random.default_rng(seed).permutation(len(ug)) % k))
    return np.array([fold[g] for g in D["game"]])


def mirror(balls, cands, fx, fy):
    """Left-right (fx) and/or top-bottom (fy) mirror of raw ball and candidate arrays."""
    b, c = balls.copy(), cands.copy()
    on = b[..., 2] > 0
    if fx:
        b[..., 0] = np.where(on, W - b[..., 0], 0)
        c[..., 1] = FLIP_X[c[..., 1].astype(int)]
        c[..., 8] = 180.0 - c[..., 8]
    if fy:
        b[..., 1] = np.where(on, L - b[..., 1], 0)
        c[..., 1] = FLIP_Y[c[..., 1].astype(int)]
        c[..., 8] = -c[..., 8]
    return b, c


def ball_feats(balls):
    """(N,16,4) -> (N,16,8): x, y (scaled to [0, 1]), on_table, one-hot ball type."""
    out = np.zeros((balls.shape[0], 16, 8), np.float32)
    out[..., 0] = balls[..., 0] / W
    out[..., 1] = balls[..., 1] / L
    out[..., 2] = balls[..., 2]
    t = balls[..., 3].astype(int)
    for k in range(5):
        out[..., 3 + k] = (t == k) * balls[..., 2]
    return out


def cand_feats(balls, cands):
    """(N,24,22): target xy, cue xy, pocket one-hot and xy, speed one-hot,
    angular tolerance, cut angle, distances, is-8-ball, aim direction."""
    tidx = cands[..., 0].astype(int)
    pidx = cands[..., 1].astype(int)
    sidx = cands[..., 2].astype(int)
    txy = np.take_along_axis(balls[..., :2], tidx[..., None].repeat(2, -1), axis=1)
    cxy = np.repeat(balls[:, :1, :2], 24, axis=1)
    phi = np.deg2rad(cands[..., 8])
    feats = [
        txy / [W, L], cxy / [W, L], np.eye(6)[pidx], POCKET_XY[pidx] / [W, L], np.eye(3)[sidx],
        cands[..., 3:4] / 10.0,
        cands[..., 4:5] / 90.0,
        cands[..., 5:7],
        (tidx == 8)[..., None].astype(np.float32),
        np.cos(phi)[..., None], np.sin(phi)[..., None],
    ]
    return np.concatenate(feats, -1).astype(np.float32)


def context(D, idx):
    """(n,8) game context for the win head: skill_self, skill_opp (one-hot), ball in hand, open table."""
    return np.concatenate([np.eye(3)[D["skill_self"][idx]], np.eye(3)[D["skill_opp"][idx]],
                           D["bih"][idx, None], D["open"][idx, None]], 1).astype(np.float32)


def state_summary(D):
    """Hand-made features for the logistic-regression win baseline."""
    b = D["balls"]
    on = b[..., 2] > 0
    t = b[..., 3]
    own = ((t == 1) & on).sum(1)
    opp = ((t == 2) & on).sum(1)
    openb = ((t == 4) & on).sum(1)
    own = np.where(D["open"] > 0, openb / 2.0, own)
    opp = np.where(D["open"] > 0, openb / 2.0, opp)
    S, O = np.eye(3)[D["skill_self"]], np.eye(3)[D["skill_opp"]]
    return np.concatenate([S, O, own[:, None] / 7, opp[:, None] / 7, D["bih"][:, None], D["open"][:, None]],
                          1).astype(np.float32)


def render(balls, H=64, Wd=32):
    """Rasterise tables into (N,5,H,Wd) images, one channel per ball type (input of the CNN)."""
    N = balls.shape[0]
    img = np.zeros((N, 5, H, Wd), np.float32)
    yy, xx = np.mgrid[0:H, 0:Wd]
    xs = (xx + 0.5) / Wd * W
    ys = (yy + 0.5) / H * L
    for i in range(16):
        on = balls[:, i, 2] > 0
        if not on.any():
            continue
        x = balls[:, i, 0][:, None, None]
        y = balls[:, i, 1][:, None, None]
        g = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 0.03 ** 2)) * on[:, None, None]
        t = balls[:, i, 3].astype(int)
        for k in range(5):
            img[:, k] += g * (t == k)[:, None, None]
    return img


# continuous skill input: standardised log noise parameters of the three trained levels
_LOG_P = np.log(np.array([[1.5, 0.10, 0.10], [0.4, 0.05, 0.04], [0.12, 0.02, 0.015]]))
_MU, _SD = _LOG_P.mean(0), _LOG_P.std(0)


def skill_code(params):
    """Noise parameters (sd aim, sd speed, sd spin) -> 3-d continuous skill input."""
    return ((np.log(np.asarray(params, float)) - _MU) / _SD).astype(np.float32)
