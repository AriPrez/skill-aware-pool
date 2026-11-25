"""Draw a table (for notebooks)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from .dataset import L, POCKET_XY, W

BALL_COLORS = {0: "white", 1: "#f2c14e", 2: "#c0392b", 3: "#111111", 4: "#f2c14e"}


def draw_table(balls, shots=(), ax=None):
    """balls: (16, 4) array. shots: list of (candidate row of `cands`, colour, label)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.4))
    T = lambda xy: (xy[1], W - xy[0])  # long side horizontal
    ax.add_patch(Rectangle((-0.07, -0.07), L + 0.14, W + 0.14, color="#3b2a1d", zorder=0))
    ax.add_patch(Rectangle((0, 0), L, W, color="#2e6b4a", zorder=1))
    for xy in POCKET_XY:
        ax.add_patch(Circle(T(xy), 0.055, color="#111", zorder=2))
    for k in range(16):
        x, y, on, t = balls[k]
        if on:
            ax.add_patch(Circle(T((x, y)), 0.0286, facecolor=BALL_COLORS[int(t)], edgecolor="#222", lw=0.8, zorder=4))
            if k > 0:
                ax.text(*T((x, y)), str(k), ha="center", va="center", fontsize=7, fontweight="bold", zorder=5,
                        color="white" if int(t) in (2, 3) else "#111")
    for cand, color, label in shots:
        tgt = T(balls[int(cand[0]), :2])
        ax.add_patch(FancyArrowPatch(T(balls[0, :2]), tgt, color=color, lw=2, arrowstyle="-", ls="--", zorder=3))
        ax.add_patch(FancyArrowPatch(tgt, T(POCKET_XY[int(cand[1])]), color=color, lw=2.5, arrowstyle="-|>",
                                     mutation_scale=16, zorder=3, label=label))
    if shots:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(shots), frameon=False)
    ax.set_xlim(-0.09, L + 0.09)
    ax.set_ylim(-0.09, W + 0.09)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
