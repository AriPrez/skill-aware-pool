"""Poster figures from results/ -> figures/*.png and *.pdf"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.ticker import NullFormatter, NullLocator

from pooladvice import dataset as ds

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUTED, GRID, AXIS = "#11224A", "#495774", "#8a8a8a", "#e4e4e4", "#b5b5b5"
SKC = ["#9CB8EB", "#527ED0", "#274893"]  # beginner, intermediate, expert
SKN = ["Beginner", "Intermediate", "Expert"]
ACCENT = "#F76DAC"
HEAT = ["#FFF8FA", "#FEC5DB", "#EC6BA6", "#992661"]
SK = ["beginner", "intermediate", "expert"]

fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": ["IBM Plex Sans"] if "IBM Plex Sans" in fonts else ["DejaVu Sans"], "font.size": 17,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "pdf.fonttype": 42, "figure.facecolor": "none", "axes.facecolor": "none", "legend.frameon": False,
})
M = json.load(open("results/metrics.json"))
NAMES = {"Random candidate": "Random", "Geometric heuristic": "Geometric heuristic", "LogReg": "Logistic regression",
         "MLP_f1.0": "MLP", "CNN_f1.0": "CNN", "DeepSets_f1.0": "DeepSets", "SetTransformer_f1.0": "Set Transformer",
         "Simulator search (16 exec.)": "Simulator search"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def bold_set_transformer(ax):
    for t in ax.get_yticklabels():
        if t.get_text() == "Set Transformer":
            t.set_fontweight("bold")
            t.set_color(INK)


def fig_pilot():
    p = json.load(open("results/pilot_noise.json"))
    best = {r[0]: 100 * r[1] for r in p}
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(list(best), list(best.values()), color=INK2, lw=2, zorder=2)
    for s, c, n, (tx, ty, ha, va) in zip([1.5, 0.4, 0.12], SKC, SKN, [(1.4, 43, "right", "top"),
                                         (0.43, 82, "left", "bottom"), (0.13, 99, "left", "bottom")]):
        ax.scatter([s], [best[s]], s=110, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.text(tx, ty, f"{n} {best[s]:.0f}%", fontsize=15.6, color=INK, ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xticks([0.12, 0.25, 0.5, 1, 2, 3])
    ax.set_xticklabels(["0.12", "0.25", "0.5", "1", "2", "3"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Aim-angle noise σ (degrees, log scale)")
    ax.set_ylabel("Best-shot success (%)")
    ax.set_ylim(0, 113)
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="x", visible=False)
    save(fig, "pilot_noise")


def fig_advice():
    A = M["advice"]
    order = [k for k in NAMES if k in A]
    fig, ax = plt.subplots(figsize=(5.4, 11.4))
    h = 0.26
    for i, k in enumerate(order):
        for j in range(3):
            m, e = A[k][SK[j]]
            y = len(order) - 1 - i + (1 - j) * h
            ax.barh(y, 100 * m, height=h - 0.04, color=SKC[j], zorder=2)
            if e > 0:
                ax.errorbar(100 * m, y, xerr=100 * e, color=INK2, lw=1.2, capsize=2.5, zorder=3)
            if k in ("SetTransformer_f1.0", "Simulator search (16 exec.)", "Geometric heuristic"):
                ax.text(100 * (m + e) + 1.2, y, f"{100 * m:.0f}", va="center", fontsize=13.7, color=INK2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[k] for k in order][::-1], fontsize=16.9)
    bold_set_transformer(ax)
    ax.set_xlabel("Success of the recommended shot (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.legend([Rectangle((0, 0), 1, 1, color=c) for c in SKC], SKN, loc="lower center",
              bbox_to_anchor=(0.4, 1.0), ncol=3, fontsize=15.6, handlelength=1.2)
    save(fig, "advice")


def fig_advice_compact():
    """Same numbers as fig_advice, as a dot plot that fits one column of the report."""
    A = M["advice"]
    order = [k for k in NAMES if k in A]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, k in enumerate(order):
        y = len(order) - 1 - i
        ax.plot([100 * A[k][s][0] for s in SK], [y] * 3, color=GRID, lw=1.2, zorder=1)
        for j in range(3):
            m, e = A[k][SK[j]]
            ax.errorbar(100 * m, y, xerr=100 * e if e > 0 else None, fmt="o", ms=10, color=SKC[j],
                        mec="white", mew=1.5, ecolor=INK2, elinewidth=1.2, capsize=2.5, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[k] for k in order][::-1])
    bold_set_transformer(ax)
    ax.set_xlabel("Success of the recommended shot (%)")
    ax.set_xlim(10, 92)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Line2D([], [], marker="o", ls="", ms=10, color=c, mec="white") for c in SKC], SKN,
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, fontsize=15, handletextpad=0.2)
    save(fig, "advice_compact")


def fig_skill():
    S = np.array(json.load(open("results/skill_analysis.json"))["all"]["success"]) * 100
    loss = S - np.diag(S)[:, None]
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    cmap = LinearSegmentedColormap.from_list("heat", HEAT)
    ax.pcolormesh(np.arange(4) - 0.5, np.arange(4) - 0.5, -loss, cmap=cmap, vmin=0, vmax=3.5,
                  edgecolors="white", linewidth=3)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    for a in range(3):
        for b in range(3):
            txt = f"{S[a, b]:.1f}%" + ("" if a == b else f"\n({loss[a, b]:+.1f})")
            ax.text(b, a, txt, ha="center", va="center", fontsize=16.9, color=INK if -loss[a, b] < 2 else "white",
                    fontweight="bold" if a == b else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Beginner", "Interm.", "Expert"], fontsize=14)
    ax.set_yticks(range(3))
    ax.set_yticklabels(SKN)
    ax.set_xlabel("…follows advice computed for")
    ax.set_ylabel("Shooter")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "skill_matrix")


def fig_learning():
    A = M["advice"]
    mean3 = lambda k: np.mean([A[k][s][0] for s in SK]) * 100
    pts = np.array([(M["n_train"][k], mean3(k)) for k in
                    [f"SetTransformer_f{f}" for f in [0.1, 0.25, 0.5, 1.0]] if k in A])
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for k, ls, label in [("Simulator search (16 exec.)", "--", "Simulator search"), ("Geometric heuristic", ":", "Geometric heuristic")]:
        ax.axhline(mean3(k), color=INK2 if ls == "--" else MUTED, lw=1.5, ls=ls)
        ax.text(pts[0, 0], mean3(k) + 0.6, label, fontsize=15.0, color=INK2)
    ax.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=2, marker="o", ms=8, markeredgecolor="white", zorder=3)
    ax.text(pts[-1, 0], pts[-1, 1] - 4.2, "Set Transformer", ha="right", fontsize=15.0, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Training tables (log scale)")
    ax.set_ylabel("Mean success, 3 skills (%)")
    ax.set_xticks(pts[:, 0])
    ax.set_xticklabels([f"{int(x):,}" for x in pts[:, 0]])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    save(fig, "learning_curve")


def fig_speed():
    S = json.load(open("results/speed.json"))
    rows = [("Simulator search", 3 * S["search_one_skill_ms"], INK)] + [
        (n, S[k], ACCENT if k == "SetTransformer" else "#a9b4cc")
        for k, n in [("CNN", "CNN"), ("SetTransformer", "Set Transformer"), ("DeepSets", "DeepSets"), ("MLP", "MLP")]]
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    base = 0.03
    for i, (n, v, c) in enumerate(rows[::-1]):
        ax.barh(i, v - base, left=base, color=c, height=0.62, zorder=2)
        ax.text(v * 1.25, i, f"{v / 1000:.1f} s" if v > 1000 else f"{v:.2f} ms", va="center", fontsize=15.6,
                color=INK, fontweight="bold" if c == ACCENT else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]])
    bold_set_transformer(ax)
    ax.axvline(10, color=INK2, lw=1.4, ls="--", zorder=3)
    ax.text(10 * 1.15, len(rows) - 0.45, "10 ms budget", color=INK2, fontsize=14.3, va="bottom")
    ax.set_xlim(base, 1e5)
    ax.set_ylim(-0.5, len(rows) + 0.15)
    ax.set_xticks([1, 1000])
    ax.set_xticklabels(["1 ms", "1 s"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", visible=False)
    save(fig, "speed")


def fig_example():
    """A test table where the advice for a beginner and for an expert differ."""
    D, _ = ds.load()
    te = np.where(D["split"] == "test")[0]
    P = np.load(sorted(glob.glob("results/preds/SetTransformer_f1.0_s*.npz"))[0])["cand"]
    fr, mask = D["fresh"][te], D["mask"][te]
    best = None
    for i in range(len(te)):
        if mask[i].sum() < 9:
            continue
        pb, px = np.where(mask[i], P[i, 0], -1).argmax(), np.where(mask[i], P[i, 2], -1).argmax()
        if pb // 3 == px // 3:  # same ball and pocket
            continue
        if fr[i, 2, pb] < 0.5 or fr[i, 2, px] < fr[i, 2, pb] or fr[i, 0, pb] <= fr[i, 0, px]:
            continue  # want: both fine for the expert, the beginner's shot easier for a beginner
        gain = (fr[i, 0, pb] - fr[i, 0, px]) + 0.5 * (fr[i, 2, px] - fr[i, 2, pb])
        if best is None or gain > best[0]:
            best = (gain, i, pb, px)
    _, i, pb, px = best
    balls, cands = D["balls"][te[i]], D["cands"][te[i]]
    W, L = ds.W, ds.L
    T = lambda xy: (xy[1], W - xy[0])  # landscape
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.add_patch(Rectangle((-0.07, -0.07), L + 0.14, W + 0.14, color="#3b2a1d", zorder=0))
    ax.add_patch(Rectangle((0, 0), L, W, color="#2e6b4a", zorder=1))
    for xy in ds.POCKET_XY:
        ax.add_patch(Circle(T(xy), 0.055, color="#111", zorder=2))
    colors = {0: "white", 1: "#f2c14e", 2: "#c0392b", 3: "#111111", 4: "#f2c14e"}
    for k in range(16):
        x, y, on, t = balls[k]
        if on:
            ax.add_patch(Circle(T((x, y)), 0.0286, facecolor=colors[int(t)], edgecolor="#222", lw=0.8, zorder=4))
            if k > 0:
                ax.text(*T((x, y)), str(k), ha="center", va="center", fontsize=7, fontweight="bold", zorder=5,
                        color="white" if int(t) in (2, 3) else "#111")
    halo = [pe.Stroke(linewidth=5.2, foreground="white"), pe.Normal()]
    for idx, c in [(pb, SKC[0]), (px, SKC[2])]:
        tgt = T(balls[int(cands[idx, 0]), :2])
        ax.add_patch(FancyArrowPatch(T(balls[0, :2]), tgt, color=c, lw=2.6, arrowstyle="-", ls=(0, (4, 2.5)),
                                     zorder=3, path_effects=halo))
        ax.add_patch(FancyArrowPatch(tgt, T(ds.POCKET_XY[int(cands[idx, 1])]), color=c, lw=3.2, arrowstyle="-|>",
                                     mutation_scale=18, zorder=3, path_effects=halo))
    ax.set_xlim(-0.09, L + 0.09)
    ax.set_ylim(-0.09, W + 0.09)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "example_table")
    print(f"example: game {D['game'][te[i]]}, shot {D['shot'][te[i]]}; beginner shot: beginner {fr[i, 0, pb]:.0%}, "
          f"expert shot: expert {fr[i, 2, px]:.0%}, beginner {fr[i, 0, px]:.0%}")


def fig_training(header=True):
    """Loss of both heads during training, with the loss being minimised written above (header).
    Validation loss of the 12 main runs; training loss from a rerun of the Set Transformer (seed 0)
    that also logged it (results/train_curve/). Without the header (for the report) -> training_loss_curves."""
    archs = [("MLP", "MLP", MUTED), ("CNN", "CNN", SKC[1]), ("DeepSets", "DeepSets", INK), ("SetTransformer", "Set Transformer", ACCENT)]
    D, _ = ds.load()
    val = D["split"] == "val"
    bce = lambda p, y: float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))
    y = D["labels"][val]
    y = np.clip(y[np.broadcast_to(D["mask"][val][:, None, :], y.shape)], 1e-7, 1 - 1e-7)
    floor = bce(y, y)  # entropy of the soft labels: the lowest loss any model can reach
    base = bce(D["win"][D["split"] == "train"].mean(), D["win"][val])  # always predict the training win rate

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True)
    for ax, key, title in [(axes[0], "val_cand", "Shot head"), (axes[1], "val_win", "Win head")]:
        for arch, label, color in archs:
            H = [json.load(open(f))["hist"] for f in sorted(glob.glob(f"results/preds/{arch}_f1.0_s*.json"))]
            L = np.array([[h[key] for h in run] for run in H])
            ep = np.arange(1, L.shape[1] + 1)
            light = 0.8 * np.ones(3) + 0.2 * np.array(matplotlib.colors.to_rgb(color))  # 20 % tint on white
            ax.fill_between(ep, L.min(0), L.max(0), color=light, lw=0)
            ax.plot(ep, L.mean(0), color=color, lw=2.4 if arch == "SetTransformer" else 1.8, label=label)
        rerun = "results/train_curve/preds/SetTransformer_f1.0_s0.json"
        if os.path.exists(rerun):
            T = [h[key.replace("val", "train")] for h in json.load(open(rerun))["hist"]]
            ax.plot(np.arange(1, len(T) + 1), T, color=ACCENT, lw=1.8, ls=(0, (4, 2)),
                    label="Set Transformer, training loss")
        ax.set_title(title, loc="left", fontsize=18, color=INK, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 40)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Loss (BCE)")

    axes[0].axhline(floor, color=INK2, lw=1.3, ls=":")
    axes[0].text(40, floor - 0.004, "label noise floor", ha="right", va="top", fontsize=13.5, color=INK2)
    axes[0].set_ylim(floor - 0.03, 0.66)

    axes[1].axhline(base, color=INK2, lw=1.3, ls="--")
    axes[1].text(40, base - 0.008, "base rate", ha="right", va="top", fontsize=13.5, color=INK2)
    axes[1].set_ylim(0.35, 1.0)
    axes[1].text(18.5, 0.975, "MLP and CNN go up to 4.3", va="top", fontsize=13.5, color=INK2)
    axes[0].legend(loc="upper right", fontsize=14, handlelength=1.4)

    if not header:
        fig.tight_layout()
        save(fig, "training_loss_curves")
        return
    fig.text(0.0, 1.20, r"$\mathcal{L} \;=\; \mathrm{BCE}(\hat{w},\, w) \;+\; \frac{1}{|M|}\sum_{k=1}^{3}\;\sum_{i \in M}"
             r"\mathrm{BCE}(\hat{s}_{k,i},\, y_{k,i})$" "        "
             r"$\mathrm{BCE}(p, y) = -\,y \log p \,-\, (1-y)\log(1-p)$", fontsize=19, color=INK, va="bottom")
    fig.text(0.0, 1.0, r"$\hat{w}, \hat{s}$: predicted probabilities.   $w$: did the shooter win (0/1).   $y_{k,i}$: success rate of candidate $i$ over 16 replays "
             r"at skill $k$.   $M$: the table's candidates, for 3 skills." "\n"
             "AdamW, one-cycle learning rate (max 1e-3), 40 epochs, batch 256, 4x mirror augmentation. "
             "Kept epoch: lowest validation loss.\nSolid: validation loss, mean of 3 seeds (band = min to max). "
             "Dashed: training loss of one Set Transformer run.",
             fontsize=13.5, color=INK2, va="bottom", linespacing=1.5)
    fig.tight_layout()
    save(fig, "training_loss")


if __name__ == "__main__":
    for f in [fig_pilot, fig_advice, fig_advice_compact, fig_skill, fig_learning, fig_speed, fig_example, fig_training,
              lambda: fig_training(header=False)]:
        f()
    print("figures written to", OUT)
