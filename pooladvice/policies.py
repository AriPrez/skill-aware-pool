"""Shot-selection policies for sim.play(): each maps a turn to a candidate index."""
import numpy as np
import torch

from . import dataset as ds
from . import sim
from .models import load_model


class NetworkAdvice:
    """Pick the candidate with the highest predicted success for the shooter's skill
    (or for a fixed `advice_skill`, to test advice meant for someone else)."""

    def __init__(self, path="results/models/SetTransformer_f1.0_s0.pt", arch="SetTransformer", advice_skill=None):
        torch.set_num_threads(1)
        self.model = load_model(path, arch)
        self.advice_skill = advice_skill

    def predict(self, table, group, cands, skill_self, skill_opp, ball_in_hand, advice_skill):
        """(win probability, success logit of every candidate). Skills are names."""
        balls = sim.encode_state(table, group)[None]
        arr, _ = sim.encode_cands(cands)
        me, opp = sim.SKILL_NAMES.index(skill_self), sim.SKILL_NAMES.index(skill_opp)
        ctx = np.concatenate([np.eye(3)[me], np.eye(3)[opp], [float(ball_in_hand), float(group is None)]])
        sk = np.eye(3, dtype=np.float32)[sim.SKILL_NAMES.index(advice_skill)]
        with torch.no_grad():
            w, c = self.model(torch.tensor(ds.ball_feats(balls)), torch.tensor(ctx[None].astype(np.float32)),
                              torch.tensor(ds.cand_feats(balls, arr[None])), torch.tensor(sk[None]), None)
        return float(torch.sigmoid(w)[0]), c[0].numpy()[: len(cands)]

    def __call__(self, turn):
        if not turn["cands"]:
            return -1
        adv = self.advice_skill or turn["skill_self"]
        _, scores = self.predict(turn["table"], turn["group"], turn["cands"], turn["skill_self"],
                                 turn["skill_opp"], turn["ball_in_hand"], adv)
        return int(np.argmax(scores))


class Heuristic:
    """Easiest ball-pocket pair (largest angular tolerance) at a fixed speed."""

    def __init__(self, speed_idx):
        self.speed_idx = speed_idx

    def __call__(self, turn):
        return min(self.speed_idx, len(turn["cands"]) - 1)


class Search:
    """Simulator search for the shooter's own skill (slow: ~2 s per table)."""

    def __init__(self, n_exec=16, retries=3):
        self.n_exec, self.retries = n_exec, retries

    def __call__(self, turn):
        if not turn["cands"]:
            return -1
        rates = sim.search(turn["table"], turn["cands"], turn["skill_self"], self.n_exec, turn["rng"], self.retries)
        return int(np.argmax(rates))
