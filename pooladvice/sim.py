"""8-ball on top of pooltool: noisy players, candidate shots, simulator search, full games.

Simplified rules: no safeties, no bank shots, no call-shot, no cushion-after-contact rule.
"""
import random
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pooltool as pt
from pooltool.ai.pot.core import (
    calc_cut_angle,
    calc_potting_angle,
    calc_shadow_ball_center,
    get_potting_point,
    viable_pockets,
)
from pooltool.events import EventType

TABLE = pt.Table.default()
R = 0.028575  # ball radius (m)
W, L = TABLE.w, TABLE.l
POCKETS = ["lb", "lc", "lt", "rb", "rc", "rt"]
BALL_IDS = ["cue"] + [str(i) for i in range(1, 16)]
SOLIDS = [str(i) for i in range(1, 8)]
STRIPES = [str(i) for i in range(9, 16)]
SPEEDS = [1.5, 2.5, 4.0]  # m/s
N_PAIRS = 8  # ball-pocket pairs kept per table
N_CAND = N_PAIRS * len(SPEEDS)
T_FINAL = 4.0  # seconds simulated per shot

# skill = execution noise: (sd aim in degrees, relative sd speed, sd spin offset)
SKILLS = {
    "beginner": (1.5, 0.10, 0.10),
    "intermediate": (0.4, 0.05, 0.04),
    "expert": (0.12, 0.02, 0.015),
}
SKILL_NAMES = list(SKILLS)

# levels never seen in training: geometric midpoints and half-step extrapolations
UNSEEN_SKILLS = {
    "novice": (2.9, 0.141, 0.158),
    "beg_int": (0.775, 0.0707, 0.0632),
    "int_exp": (0.219, 0.0316, 0.0245),
    "pro": (0.066, 0.0126, 0.0092),
}


# ---------------------------------------------------------------- table helpers

def on_table(table, bid):
    return table.balls[bid].state.s != 4


def place_cue(table, xy):
    rvw = np.zeros((3, 3))
    rvw[0] = [xy[0], xy[1], R]
    table.balls["cue"].state = pt.objects.BallState(rvw=rvw, s=0, t=0)


def free_spot(table, xy):
    if not (2 * R < xy[0] < W - 2 * R and 2 * R < xy[1] < L - 2 * R):
        return False
    for bid in BALL_IDS[1:]:
        if on_table(table, bid) and np.linalg.norm(table.balls[bid].xyz[:2] - xy) < 2.2 * R:
            return False
    return True


def snapshot(table):
    """Copy of a resting table without its event history."""
    s = table.copy()
    s.reset_history()
    return s


def settle(table):
    """Snapshot after a shot; balls still rolling at T_FINAL are stopped where they are."""
    s = snapshot(table)
    for b in s.balls.values():
        if b.state.s != 4:
            b.state.rvw[1:] = 0
            b.state.s = 0
    return s


def seed_pooltool(rng):
    """pooltool draws from the global random generators (rack jitter, some collisions).
    Seeding them from rng makes every game reproducible."""
    seed = int(rng.integers(2 ** 31))
    random.seed(seed)
    np.random.seed(seed)


def new_rack(rng):
    seed_pooltool(rng)
    balls = pt.get_rack(pt.GameType.EIGHTBALL, TABLE, spacing_factor=1e-3)
    table = pt.System(table=TABLE, balls=balls, cue=pt.Cue(cue_ball_id="cue"))
    place_cue(table, np.array([W / 2 + rng.uniform(-0.25, 0.25), L / 4]))
    return table


def table_from_balls(balls):
    """Rebuild a table from a (16, 4) ball array (x, y, on_table, type)."""
    seed_pooltool(np.random.default_rng(0))  # the rack's random ball orientations affect later shots
    rack = pt.get_rack(pt.GameType.EIGHTBALL, TABLE, spacing_factor=1e-3)
    table = pt.System(table=TABLE, balls=rack, cue=pt.Cue(cue_ball_id="cue"))
    for i, bid in enumerate(BALL_IDS):
        rvw = np.zeros((3, 3))
        if balls[i, 2] > 0:
            rvw[0] = [balls[i, 0], balls[i, 1], R]
            s = 0
        else:
            rvw[0] = [-5.0 - 0.2 * i, -5.0, R]  # pocketed: parked off the table
            s = 4
        table.balls[bid].state = pt.objects.BallState(rvw=rvw, s=s, t=0)
    return snapshot(table)


def groups_from_record(rec):
    """Ball groups [shooter, opponent] stored in a record."""
    if rec["open"]:
        return [None, None]
    mine = "solids" if int(rec["balls"][1, 3]) == 1 else "stripes"
    return [mine, "stripes" if mine == "solids" else "solids"]


# ---------------------------------------------------------------- candidate shots

def legal_targets(table, group):
    """group: None (open table), 'solids' or 'stripes'."""
    if group is None:
        return [b for b in SOLIDS + STRIPES if on_table(table, b)]
    own = SOLIDS if group == "solids" else STRIPES
    left = [b for b in own if on_table(table, b)]
    return left if left else ["8"]


def list_candidates(table, targets):
    """The 8 easiest unobstructed ball-pocket pairs, each at 3 speeds. Easiest first."""
    cue = table.balls["cue"]
    balls_on = [b for b in table.balls.values() if b.state.s != 4]
    pairs = []
    for tid in targets:
        ball = table.balls[tid]
        for pid, prec in viable_pockets(cue, ball, table.table, balls_on):
            pocket = table.table.pockets[pid]
            ghost = calc_shadow_ball_center(ball, table.table, pocket)
            pp = get_potting_point(ball, table.table, pocket)
            pairs.append(dict(
                target=tid,
                pocket=pid,
                prec=float(prec),  # angular tolerance (deg)
                phi=float(calc_potting_angle(cue, ball, table.table, pocket)),
                cut=float(abs(calc_cut_angle(cue.xyz[:2], ghost, pp))),
                d_cue=float(np.linalg.norm(ghost - cue.xyz[:2])),
                d_pocket=float(np.linalg.norm(pp - ball.xyz[:2])),
            ))
    pairs.sort(key=lambda p: -p["prec"])
    cands = []
    for p in pairs[:N_PAIRS]:
        for si, v in enumerate(SPEEDS):
            cands.append(dict(p, speed_idx=si, V0=v))
    return cands


CAND_FEATS = ["target_idx", "pocket_idx", "speed_idx", "prec", "cut", "d_cue", "d_pocket", "V0", "phi"]


def encode_cands(cands):
    arr = np.zeros((N_CAND, len(CAND_FEATS)), np.float32)
    mask = np.zeros(N_CAND, bool)
    for i, c in enumerate(cands):
        arr[i] = [BALL_IDS.index(c["target"]), POCKETS.index(c["pocket"]), c["speed_idx"],
                  c["prec"], c["cut"], c["d_cue"], c["d_pocket"], c["V0"], c["phi"]]
        mask[i] = True
    return arr, mask


def encode_state(table, group):
    """(16, 4): x, y, on_table, type (0 cue, 1 own, 2 opponent, 3 eight, 4 open table)."""
    out = np.zeros((16, 4), np.float32)
    for i, bid in enumerate(BALL_IDS):
        b = table.balls[bid]
        on = b.state.s != 4
        out[i, 0], out[i, 1] = (b.xyz[0], b.xyz[1]) if on else (0.0, 0.0)
        out[i, 2] = float(on)
        if bid == "cue":
            t = 0
        elif bid == "8":
            t = 3
        elif group is None:
            t = 4
        else:
            t = 1 if (bid in SOLIDS) == (group == "solids") else 2
        out[i, 3] = t
    return out


# ---------------------------------------------------------------- shots

def _execute_once(table, phi, V0, skill, rng, a, b):
    sd_phi, sd_v, sd_ab = SKILLS[skill]
    seed_pooltool(rng)
    s = table.copy()
    s.cue.set_state(
        V0=float(np.clip(V0 * (1 + sd_v * rng.standard_normal()), 0.2, 9.0)),
        phi=float(phi + sd_phi * rng.standard_normal()),
        theta=0.0,
        a=float(np.clip(a + sd_ab * rng.standard_normal(), -0.5, 0.5)),
        b=float(np.clip(b + sd_ab * rng.standard_normal(), -0.5, 0.5)),
    )
    pt.simulate(s, inplace=True, t_final=T_FINAL)
    first, pocketed = None, {}
    for ev in s.events:
        if ev.event_type == EventType.BALL_BALL and first is None and "cue" in ev.ids:
            first = ev.ids[0] if ev.ids[1] == "cue" else ev.ids[1]
        elif ev.event_type == EventType.BALL_POCKET:
            pocketed[ev.ids[0]] = ev.ids[1]
    return s, first, pocketed


def execute(table, phi, V0, skill, rng, a=0.0, b=0.0, retries=0):
    """Play one shot with the player's noise. Returns (table after, first ball hit, {ball: pocket}).

    pooltool rarely fails on an odd collision. With retries > 0 the noise is redrawn;
    if every try fails the shot counts as a miss.
    """
    if retries == 0:
        return _execute_once(table, phi, V0, skill, rng, a, b)
    for _ in range(retries + 1):
        try:
            return _execute_once(table, phi, V0, skill, rng, a, b)
        except Exception:
            pass
    return table.copy(), None, {}


def shot_success(cand, first, pocketed):
    """Right ball first, into the right pocket, no scratch, no early 8."""
    tgt = cand["target"]
    return (
        first == tgt
        and pocketed.get(tgt) == cand["pocket"]
        and "cue" not in pocketed
        and (tgt == "8" or "8" not in pocketed)
    )


def search(table, cands, skill, n_exec, rng, retries=0):
    """Simulator search: success rate of every candidate over n_exec noisy executions."""
    rates = np.zeros(len(cands))
    for i, c in enumerate(cands):
        k = 0
        for _ in range(n_exec):
            _, first, pocketed = execute(table, c["phi"], c["V0"], skill, rng, retries=retries)
            k += shot_success(c, first, pocketed)
        rates[i] = k / n_exec
    return rates


# ---------------------------------------------------------------- games

def break_shot(rng):
    while True:
        table = new_rack(rng)
        phi = pt.aim.at_ball(table, "1") + 0.4 * rng.standard_normal()
        table.cue.set_state(V0=7.5 + 0.5 * rng.standard_normal(), phi=phi, theta=0, a=0, b=0.1)
        seed_pooltool(rng)
        pt.simulate(table, inplace=True, t_final=12)
        pocketed = {e.ids[0] for e in table.events if e.event_type == EventType.BALL_POCKET}
        if "8" not in pocketed:  # otherwise re-rack
            return snapshot(table), pocketed


def place_ball_in_hand(table, targets, rng, n_try=12):
    """Try random free spots and keep the one with the easiest pot."""
    best, best_prec, tries = None, -1.0, 0
    while tries < n_try:
        xy = rng.uniform([2 * R, 2 * R], [W - 2 * R, L - 2 * R])
        if not free_spot(table, xy):
            continue
        tries += 1
        place_cue(table, xy)
        c = list_candidates(table, targets)
        prec = c[0]["prec"] if c else 0.0
        if prec > best_prec:
            best, best_prec = xy, prec
    place_cue(table, best)


def play(table, groups, shooter, ball_in_hand, skills, policies, rng, max_shots=150, retries=0):
    """Play from a position until someone pots the 8.

    skills: skill name of players 0 and 1. policies: one per player, called on every turn as
    policy(turn) -> index of the chosen candidate, or -1 when turn["cands"] is empty.
    Returns (winner or None if max_shots is reached, number of shots).
    """
    groups = list(groups)
    for shot in range(max_shots):
        me, opp = shooter, 1 - shooter
        targets = legal_targets(table, groups[me])
        if ball_in_hand:
            place_ball_in_hand(table, targets, rng)
        cands = list_candidates(table, targets)
        turn = dict(table=table, cands=cands, group=groups[me], shooter=me, shot=shot,
                    skill_self=skills[me], skill_opp=skills[opp], ball_in_hand=ball_in_hand, rng=rng)
        choice = policies[me](turn)
        if choice >= 0:
            c = cands[choice]
            phi, V0 = c["phi"], c["V0"]
        else:  # no clean pot: hit the nearest legal ball full at medium speed
            cue_xy = table.balls["cue"].xyz[:2]
            tid = min(targets, key=lambda t: np.linalg.norm(table.balls[t].xyz[:2] - cue_xy))
            phi, V0 = pt.aim.at_ball(table, tid), 2.5

        after, first, pocketed = execute(table, phi, V0, skills[me], rng, retries=retries)
        made = {b for b in pocketed if b != "cue"}
        foul = ("cue" in pocketed) or (first is None) or (first not in targets)
        if "8" in made:
            return (me if (targets == ["8"] and not foul) else opp), shot + 1
        if groups[me] is None and not foul:
            legal_made = [b for b in made if b != "8"]
            if legal_made:
                pref = c["target"] if (choice >= 0 and c["target"] in legal_made) else sorted(legal_made, key=int)[0]
                groups[me] = "solids" if pref in SOLIDS else "stripes"
                groups[opp] = "stripes" if groups[me] == "solids" else "solids"
        table = settle(after)
        if foul:
            ball_in_hand, shooter = True, opp
        else:
            ball_in_hand = False
            own = set(SOLIDS if groups[me] == "solids" else STRIPES) if groups[me] else set()
            if not (made & own):
                shooter = opp
    return None, max_shots


def new_game(skills, policies, rng, max_shots=150, retries=0):
    """Break, then play. Same arguments and return value as play()."""
    table, pocketed = break_shot(rng)
    ball_in_hand = "cue" in pocketed
    shooter = 1 if (ball_in_hand or not (pocketed - {"cue"})) else 0
    return play(table, [None, None], shooter, ball_in_hand, skills, policies, rng, max_shots, retries)


def generate_game(game_id, skills, rng, n_exec=16, n_fresh=0):
    """One labelled game for the dataset. Both players follow the simulator search for their own skill.

    Every table gets success labels for all three skills (n_exec executions per candidate) and,
    if n_fresh > 0, an independent second set used only to score advice. Returns the list of
    records, or None if the game hit the shot limit.
    """
    records = []

    def label_and_choose(turn):
        cands, table = turn["cands"], turn["table"]
        rec = dict(
            game=game_id, shot=turn["shot"], shooter=turn["shooter"],
            skill_self=SKILL_NAMES.index(turn["skill_self"]), skill_opp=SKILL_NAMES.index(turn["skill_opp"]),
            bih=turn["ball_in_hand"], open=turn["group"] is None,
            balls=encode_state(table, turn["group"]), n_cand=len(cands),
        )
        rec["cands"], rec["mask"] = encode_cands(cands)
        labels = np.full((3, N_CAND), np.nan, np.float32)
        fresh = np.full((3, N_CAND), np.nan, np.float32)
        choice = -1
        if cands:
            for k, sk in enumerate(SKILL_NAMES):
                labels[k, : len(cands)] = search(table, cands, sk, n_exec, turn["rng"])
                if n_fresh:
                    fresh[k, : len(cands)] = search(table, cands, sk, n_fresh, turn["rng"])
            # ties go to the easier shot (candidates are sorted easiest first)
            choice = int(np.argmax(labels[rec["skill_self"], : len(cands)]))
        rec["labels"], rec["fresh"], rec["choice"] = labels, fresh, choice
        records.append(rec)
        return choice

    winner, _ = new_game(skills, [label_and_choose, label_and_choose], rng)
    if winner is None:
        return None
    for r in records:
        r["win"] = int(r["shooter"] == winner)
    return records
