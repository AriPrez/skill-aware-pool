"""Four table encoders sharing the same two heads.

Every model maps (balls, context, candidates, skill) to
    win logit (B,)       for the shooter winning the game
    shot logits (B,24)   for each candidate shot succeeding at the given skill
"""
import torch
import torch.nn as nn

BALL_F, CAND_F, CTX_F = 8, 22, 8


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Heads(nn.Module):
    """Win head on [table, context]; shot head on [table, candidate, shooter skill]."""

    def __init__(self, d, skill_aware=True):
        super().__init__()
        self.skill_aware = skill_aware
        self.win = mlp(d + CTX_F, 128, 1)
        self.cand_in = nn.Linear(CAND_F, d)
        self.cand = mlp(d + d + (3 if skill_aware else 0), 128, 1)

    def forward(self, h, ctx, cand, skill, cand_ctx=None):
        win = self.win(torch.cat([h, ctx], -1)).squeeze(-1)
        c = self.cand_in(cand)
        if cand_ctx is None:  # same table vector for every candidate
            cand_ctx = h[:, None].expand(-1, c.shape[1], -1)
        z = [cand_ctx, c]
        if self.skill_aware:
            z.append(skill[:, None].expand(-1, c.shape[1], -1))
        return win, self.cand(torch.cat(z, -1)).squeeze(-1)


class MLP(nn.Module):
    """16 fixed ball slots, flattened."""

    def __init__(self, d=128, skill_aware=True):
        super().__init__()
        self.enc = mlp(16 * BALL_F, 256, d, n=2)
        self.heads = Heads(d, skill_aware)

    def forward(self, balls, ctx, cand, skill, img=None):
        return self.heads(self.enc(balls.flatten(1)), ctx, cand, skill)


class DeepSets(nn.Module):
    """Balls as a set: per-ball MLP, then sum and max pooling."""

    def __init__(self, d=128, skill_aware=True):
        super().__init__()
        self.phi = mlp(BALL_F, 128, d, n=2)
        self.rho = mlp(2 * d, 128, d, n=1)
        self.heads = Heads(d, skill_aware)

    def forward(self, balls, ctx, cand, skill, img=None):
        on = balls[..., 2:3]
        e = self.phi(balls) * on
        h = torch.cat([e.sum(1) / 8.0, (e - 1e4 * (1 - on)).max(1).values], -1)
        return self.heads(self.rho(h), ctx, cand, skill)


class MAB(nn.Module):
    """Multihead attention block (Lee et al., 2019)."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d, n=1)

    def forward(self, q, k, key_padding_mask=None):
        h = self.ln1(q + self.att(q, k, k, key_padding_mask=key_padding_mask)[0])
        return self.ln2(h + self.ff(h))


class SetTransformer(nn.Module):
    """Two self-attention blocks over the balls, attention pooling, and
    candidates that attend to the balls before the shot head."""

    def __init__(self, d=128, skill_aware=True):
        super().__init__()
        self.emb = nn.Linear(BALL_F, d)
        self.sab = nn.ModuleList([MAB(d), MAB(d)])
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.pma = MAB(d)
        self.cross = MAB(d)
        self.heads = Heads(d, skill_aware)

    def forward(self, balls, ctx, cand, skill, img=None):
        pad = balls[..., 2] < 0.5  # pocketed balls are masked out
        x = self.emb(balls)
        for m in self.sab:
            x = m(x, x, pad)
        h = self.pma(self.seed.expand(x.shape[0], -1, -1), x, pad).squeeze(1)
        cctx = self.cross(self.heads.cand_in(cand), x, pad)
        return self.heads(h, ctx, cand, skill, cand_ctx=cctx)


class CNN(nn.Module):
    """Table as a 64x32 image, one channel per ball type, plus coordinate channels."""

    def __init__(self, d=128, skill_aware=True):
        super().__init__()
        c = 32
        self.net = nn.Sequential(
            nn.Conv2d(5 + 2, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(2 * c * 8 * 4, d),
        )
        self.heads = Heads(d, skill_aware)

    def forward(self, balls, ctx, cand, skill, img=None):
        B, _, H, Wd = img.shape
        yy = torch.linspace(0, 1, H, device=img.device)[None, None, :, None].expand(B, 1, H, Wd)
        xx = torch.linspace(0, 1, Wd, device=img.device)[None, None, None, :].expand(B, 1, H, Wd)
        return self.heads(self.net(torch.cat([img, xx, yy], 1)), ctx, cand, skill)


ARCHS = {"MLP": MLP, "DeepSets": DeepSets, "SetTransformer": SetTransformer, "CNN": CNN}


def load_model(path, arch, skill_aware=True):
    m = ARCHS[arch](skill_aware=skill_aware)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()
