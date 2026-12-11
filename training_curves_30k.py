"""
training_curves_30k.py -- per-seed training curves for the 30k-episode VDN runs, one figure per bag row.

  figures/training_curves_30k_bag<r>.png

Columns: full view | partial view. Rows:
  1. greedy policy length: the frozen greedy policy is rolled out every 1,000 episodes (from the
     training log). One strip per seed, cell = steps to deliver (30 = not delivered).
  2. training win rate (rolling mean over 500 episodes, with epsilon-greedy exploration)
  3. training return  (rolling mean over 500 episodes)
Dashed line = end of the epsilon decay (episode 15,000; epsilon stays at 0.05 after it).
"""

from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # categorical slots 1-5
EPISODES, W = 30000, 500


def paths(row, obs, seed):
    base = "runs" if row == 1 else f"runs/bag{row}"
    return (os.path.join(base, f"vdn_{obs}_{EPISODES}ep_seed{seed}_log.json"),
            os.path.join(base, "logs", f"vdn_{obs}_{EPISODES}ep_seed{seed}.txt"))


def greedy_from_txt(path):
    eps, T = [], []
    for line in open(path):
        m = re.search(r"ep\s+(\d+).*greedy T=(\d+)", line)
        if m:
            eps.append(int(m.group(1))); T.append(int(m.group(2)))
    return eps, T


def rolling(x, w=W):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0))
    return np.arange(w, len(x) + 1), (c[w:] - c[:-w]) / w


def figure(row, out):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.4), gridspec_kw=dict(height_ratios=[1.0, 1.25, 1.25]))
    bounds = [4.5, 5.5, 6.5, 7.5, 8.5, 12.5, 30.5]
    cols = ["#1d5fae", "#3f86dc", "#7eaee9", "#b9d2f3", "#f2c9c8", "#e34948"]
    cmap, norm = ListedColormap(cols), BoundaryNorm(bounds, len(cols))
    found = False
    for j, obs in enumerate(["full", "partial"]):
        strips, xs = [], None
        for seed in range(5):
            jp, tp = paths(row, obs, seed)
            if not (os.path.exists(jp) and os.path.exists(tp)):
                continue
            found = True
            log = json.load(open(jp))["log"]
            eps, T = greedy_from_txt(tp)
            strips.append((seed, T)); xs = eps
            c = SEED_COLORS[seed]
            for i, key in [(1, "win"), (2, "return")]:
                x, y = rolling(log[key])
                axes[i, j].plot(x, y, color=c, lw=1.6, label=f"seed {seed}")
        ax = axes[0, j]
        if strips:
            M = np.array([T for _, T in strips])
            ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                      extent=(xs[0] - 500, xs[-1] + 500, len(strips) - 0.5, -0.5))
            for r_, (seed, T) in enumerate(strips):
                for e, t in zip(xs, T):
                    if e % 2000 == 0 or t != 5:
                        ax.text(e, r_, str(t), ha="center", va="center", fontsize=6.5,
                                color="white" if t <= 6 or t > 12 else INK)
            ax.set_yticks(range(len(strips)), [f"seed {s}  (final {T[-1]})" for s, T in strips])
            ax.tick_params(axis="y", length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        ax.set_title(f"obs={obs}: greedy policy, steps to deliver", loc="left", fontsize=9.5)
        axes[1, j].set_title(f"obs={obs}: training win rate (delivered in ≤ 8 steps), rolling {W}", loc="left", fontsize=9.5)
        axes[2, j].set_title(f"obs={obs}: training return, rolling {W}", loc="left", fontsize=9.5)
        axes[1, j].set_ylim(-0.02, 1.02)
        for i in (0, 1, 2):
            axes[i, j].set_xlim(0, EPISODES + 500)
            axes[i, j].axvline(EPISODES / 2, color=INK2, lw=1, ls="--")
        for i in (1, 2):
            axes[i, j].grid(axis="y", color=GRID, lw=0.8)
        axes[2, j].set_xlabel("training episode")
    if not found:
        plt.close(fig); return False
    axes[1, 0].legend(frameon=False, fontsize=8.5, loc="lower right", ncol=5)
    axes[2, 1].text(EPISODES / 2 + 300, axes[2, 1].get_ylim()[0] + 1, "ε reaches 0.05", fontsize=8, color=INK2)
    fig.suptitle(f"VDN training, 30k episodes, 5 seeds — bag starts on row {row}\n"
                 "Top: the greedy (frozen) policy checked every 1,000 episodes; 5 = optimal, > 8 = loss, 30 = never "
                 "delivered. Middle and bottom: training episodes, including ε-greedy exploration.",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=125)
    plt.close(fig)
    return True


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    for r in (1, 2, 3, 4):
        out = f"figures/training_curves_30k_bag{r}.png"
        print(r, "written" if figure(r, out) else "no logs yet")
