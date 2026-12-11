"""
visualize.py -- pictures of the Porter game and of the VDN results.

  python visualize.py                       # everything below, from runs/ and results/
  python visualize.py --gif-only            # just the game animations

Produces in figures/:
  game_clean.gif            trained VDN team playing without a fault
  game_fault.gif            same team, agent A's action replaced for one step
  training_curves.png       rolling win rate and return, 15k vs 30k episodes
  fault_winrate.png         win rate / return: no fault vs fault on A
  fault_heatmap_<cfg>.png   win rate per (fault step, fault action)
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from porter_environment import ACTION_NAMES, N_ROWS
from vdn import VDNPolicy, WIN_MAX_STEPS

# reference palette (light)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C15, C30 = "#2a78d6", "#eb6834"          # categorical slots 1, 2
CA, CB = "#2a78d6", "#1baf7a"            # agent A blue, agent B aqua
BAG, FAULT = "#8a6a3b", "#e34948"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


# --------------------------------------------------------------------------
# Game rendering
# --------------------------------------------------------------------------
def draw_state(ax, state, t, actions=None, intended=None, fault=False, title=""):
    rA, rB, bag, gA, gB = state
    ax.clear()
    ax.set_xlim(-0.8, 3.0); ax.set_ylim(N_ROWS + 0.75, -2.0)
    ax.set_aspect("equal"); ax.axis("off")
    for r in range(N_ROWS):
        for lane in range(2):
            fc = "#e8f3ea" if r == 0 else ("#f1f0ec" if r == N_ROWS - 1 else SURFACE)
            ax.add_patch(patches.FancyBboxPatch((lane * 1.0 + 0.05 + 0.5 * lane - 0.45, r - 0.45), 0.9, 0.9,
                         boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=GRID, lw=1))
        ax.text(-0.55, r, f"{r}", ha="right", va="center", color=INK2, fontsize=9)
    ax.text(2.55, 0, "goal", ha="left", va="center", color="#008300", fontsize=9)
    ax.text(2.55, N_ROWS - 1, "start", ha="left", va="center", color=INK2, fontsize=9)
    xs = [0.05 - 0.45 + 0.45, 1.55 - 0.45 + 0.45]           # lane centres: 0.05, 1.55
    # bag spanning both lanes
    if bag is not None:
        ax.add_patch(patches.FancyBboxPatch((xs[0] - 0.05, bag - 0.12), xs[1] - xs[0] + 0.1, 0.24,
                     boxstyle="round,pad=0,rounding_size=0.08", fc=BAG, ec="none", zorder=2))
        for x in xs:
            ax.add_patch(patches.Circle((x, bag), 0.09, fc=SURFACE, ec=BAG, lw=2, zorder=3))
    for i, (r, g, c, name) in enumerate([(rA, gA, CA, "A"), (rB, gB, CB, "B")]):
        x = xs[i] + (-0.22 if i == 0 else 0.22)
        ec = FAULT if (fault and i == 0) else INK
        ax.add_patch(patches.Circle((x, r), 0.2, fc=c, ec=ec, lw=3 if (fault and i == 0) else 1, zorder=4))
        ax.text(x, r, name, ha="center", va="center", color="white", fontsize=11, weight="bold", zorder=5)
        if g:
            ax.plot([x, xs[i]], [r, r], color=INK, lw=2.5, zorder=3.5)
    head = f"{title}\nt = {t}"
    ax.text(1.0, -1.9, head, ha="center", va="top", fontsize=11, color=INK)
    if actions is not None:
        aA = ACTION_NAMES[actions[0]]
        msg = f"last step  A: {aA}   B: {ACTION_NAMES[actions[1]]}"
        ax.text(1.0, -0.72, msg, ha="center", va="center", fontsize=9.5, color=INK2)
        if fault:
            ax.text(1.0, N_ROWS - 0.1, f"FAULT: A did {aA} instead of {ACTION_NAMES[intended[0]]}",
                    ha="center", va="top", fontsize=9.5, color=FAULT, weight="bold")


def episode_gif(trace, path, title, result):
    fig, ax = plt.subplots(figsize=(3.6, 5.2), dpi=110)
    frames = list(trace) + [trace[-1]] * 3

    def update(k):
        fr = frames[k]
        draw_state(ax, fr["state"], fr["t"], fr.get("actions"), fr.get("intended"),
                   bool(fr.get("fault")), title)
        if k >= len(trace) - 1:
            verdict = "WIN" if result["win"] else "LOSS"
            col = "#008300" if result["win"] else FAULT
            ax.text(1.0, N_ROWS + 0.3, f"{verdict}: delivered in {result['T']} steps, return {result['ret']:+.0f}"
                    if result["delivered"] else f"LOSS: not delivered, return {result['ret']:+.0f}",
                    ha="center", va="top", fontsize=9.5, color=col, weight="bold")
    anim = FuncAnimation(fig, update, frames=len(frames), interval=800)
    anim.save(path, writer=PillowWriter(fps=1.25))
    plt.close(fig)


def make_gifs(model_path, out, fault_t=None, fault_action=None):
    from evaluate_faults import run_episode
    policy, cfg = VDNPolicy.load(model_path)
    clean = run_episode(policy, cfg, record=True)
    episode_gif(clean["trace"], os.path.join(out, "game_clean.gif"), "VDN team, no fault", clean)
    if fault_t is None:   # pick the costliest wrong-action fault for this model
        best = None
        for t in range(clean["T"]):
            for f in range(len(ACTION_NAMES)):
                r = run_episode(policy, cfg, t, f)
                if r["intended_at_fault"] == f:
                    continue
                if best is None or r["T"] > best[2]:
                    best = (t, f, r["T"])
        fault_t, fault_action = best[0], best[1]
    faulty = run_episode(policy, cfg, fault_t, fault_action, record=True)
    episode_gif(faulty["trace"], os.path.join(out, "game_fault.gif"),
                f"Fault on A at t={fault_t}", faulty)
    return clean, faulty, (fault_t, fault_action)


# --------------------------------------------------------------------------
# Result plots
# --------------------------------------------------------------------------
def rolling(x, w):
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0))
    out = (c[w:] - c[:-w]) / w
    return np.arange(w, len(x) + 1), out


def training_curves(runs, out, w=500):
    logs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(runs, "*_log.json")))]
    modes = sorted({l["config"]["obs_mode"] for l in logs})
    fig, axes = plt.subplots(len(modes), 2, figsize=(11, 3.6 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        for eps, col in [(15000, C15), (30000, C30)]:
            sel = [l for l in logs if l["config"]["obs_mode"] == mode and l["config"]["episodes"] == eps]
            if not sel:
                continue
            for j, key in enumerate(["win", "return"]):
                ys = np.array([rolling(l["log"][key], w)[1] for l in sel])
                xs = rolling(sel[0]["log"][key], w)[0]
                ax = axes[i, j]
                ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.15, lw=0)
                ax.plot(xs, ys.mean(0), color=col, lw=2, label=f"{eps // 1000}k episodes ({len(sel)} seeds)")
        axes[i, 0].set_title(f"obs={mode}: training win rate (delivered in ≤{WIN_MAX_STEPS} steps)", loc="left", fontsize=10.5)
        axes[i, 1].set_title(f"obs={mode}: training return", loc="left", fontsize=10.5)
        axes[i, 0].set_ylim(-0.02, 1.02)
        for ax in axes[i]:
            ax.set_xlabel("episode"); ax.grid(axis="y", color=GRID, lw=0.8)
        axes[i, 0].legend(frameon=False, loc="lower right")
    fig.text(0.01, 0.003, f"Rolling mean over {w} episodes with ε-greedy exploration; band = min–max over seeds.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=130)
    plt.close(fig)


def fault_bars(results, out):
    S = json.load(open(results))["summary"]
    keys = sorted(S, key=lambda k: (S[k]["obs_mode"], S[k]["episodes"]))
    conds = [("clean", "no fault"), ("wrong_action_fault", "wrong-action fault on A"),
             ("random_action_fault", "random-action fault on A")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    x = np.arange(len(keys)); w = 0.26
    cols = ["#9cbfe9", C15, "#174f93"]   # blue ramp: light -> dark
    for m, (metric, label) in enumerate([("win_rate", "win rate"), ("mean_return", "mean undiscounted return")]):
        ax = axes[m]
        for c, (k, name) in enumerate(conds):
            vals = [S[key][k][metric] for key in keys]
            bars = ax.bar(x + (c - 1) * w, vals, w - 0.02, color=cols[c], label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (0.01 if metric == "win_rate" else 0.1),
                        f"{v:.2f}" if metric == "win_rate" else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [f"{S[k]['obs_mode']}\n{S[k]['episodes'] // 1000}k ep" for k in keys])
        ax.set_title(label, loc="left", fontsize=10.5); ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if metric == "win_rate":
            ax.set_ylim(0, 1.12)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fault_winrate.png"), dpi=130)
    plt.close(fig)


def fault_heatmaps(results, out):
    D = json.load(open(results))
    for key, s in D["summary"].items():
        models = [m for m in D["models"]
                  if m["config"]["obs_mode"] == s["obs_mode"] and m["config"]["episodes"] == s["episodes"]]
        T = max(m["clean"]["T"] for m in models)
        win = np.full((len(ACTION_NAMES), T), np.nan); cnt = np.zeros_like(win); acc = np.zeros_like(win)
        for m in models:
            for f in m["faults"]:
                if f["wrong"]:
                    acc[f["fault_action"], f["fault_t"]] += f["win"]
                    cnt[f["fault_action"], f["fault_t"]] += 1
        mask = cnt > 0
        win[mask] = acc[mask] / cnt[mask]
        fig, ax = plt.subplots(figsize=(1.0 + 0.9 * T, 3.4))
        im = ax.imshow(win, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for a in range(len(ACTION_NAMES)):
            for t in range(T):
                if mask[a, t]:
                    v = win[a, t]
                    ax.text(t, a, f"{v:.2f}\n(n={int(cnt[a, t])})", ha="center", va="center", fontsize=7.5,
                            color="white" if v > 0.6 else INK)
                else:
                    ax.text(t, a, "—", ha="center", va="center", color=INK2, fontsize=8)
        ax.set_xticks(range(T), [str(t) for t in range(T)]); ax.set_yticks(range(len(ACTION_NAMES)), ACTION_NAMES)
        ax.set_xlabel("fault time step t (A's action replaced)"); ax.set_ylabel("action A was forced to take")
        ax.set_title(f"Win rate after one wrong-action fault on A — obs={s['obs_mode']}, "
                     f"{s['episodes'] // 1000}k episodes, {s['n_seeds']} seeds", loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.03); cb.set_label("win rate", color=INK2)
        cb.outline.set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fault_heatmap_{key}.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results/fault_results.json")
    p.add_argument("--out", default="figures")
    p.add_argument("--model", default="runs/vdn_full_30000ep_seed0.pt")
    p.add_argument("--fault-t", type=int, default=None)
    p.add_argument("--fault-action", type=int, default=None)
    p.add_argument("--gif-only", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clean, faulty, ft = make_gifs(a.model, a.out, a.fault_t, a.fault_action)
    print(f"GIFs: clean T={clean['T']} win={clean['win']}; fault at t={ft[0]} "
          f"A->{ACTION_NAMES[ft[1]]}: T={faulty['T']} win={faulty['win']}")
    if not a.gif_only:
        training_curves(a.runs, a.out)
        fault_bars(a.results, a.out)
        fault_heatmaps(a.results, a.out)
        print("figures written to", a.out)
