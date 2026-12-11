"""
make_slide_figure.py -- "A fault costs the most at the joint push" figure, from the 30k-episode runs.

Bag on row 1, frozen VDN, 5 seeds per view. Agent A's action is replaced at one step t by each of
the 4 actions it did not choose. Returns are discounted with gamma = 0.99.
  (a) random fault    : mean over A's 4 alternatives, then mean over seeds
  (b) worst-case fault: lowest return among A's 4 alternatives, then mean over seeds
Dashed lines: the same teams without a fault (mean over seeds).

Writes figures/slide_fault_by_step_30k.png and .pdf
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_FULL, C_PART, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
EPISODES, T_MAX = 30000, 5          # fault steps 0..4: every seed's fault-free episode reaches them

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK, "ytick.color": INK})

D = json.load(open("results/fault_results.json"))
curves = {}
for obs in ["full", "partial"]:
    ms = [m for m in D["models"] if m["config"]["obs_mode"] == obs and m["config"]["episodes"] == EPISODES
          and m["config"]["bag_row"] == 1]
    assert len(ms) == 5, (obs, len(ms))
    clean = np.mean([m["clean"]["disc_ret"] for m in ms])
    mean4, worst = [], []
    for t in range(T_MAX):
        per_mean, per_worst = [], []
        for m in ms:
            w = [f["disc_ret"] for f in m["faults"] if f["wrong"] and f["fault_t"] == t]
            assert len(w) == 4, (obs, m["config"]["seed"], t, len(w))
            per_mean.append(np.mean(w)); per_worst.append(min(w))
        mean4.append(np.mean(per_mean)); worst.append(np.mean(per_worst))
    curves[obs] = dict(clean=clean, mean4=mean4, worst=worst,
                       clean_T=[m["clean"]["T"] for m in ms])
    print(obs, "no fault %.2f" % clean, "mean4", np.round(mean4, 2), "worst", np.round(worst, 2),
          "clean T", curves[obs]["clean_T"])

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
x = np.arange(T_MAX)
for ax, key, title in [(axes[0], "mean4", "(a) random fault (mean over A's 4 alternatives)"),
                       (axes[1], "worst", "(b) worst-case fault")]:
    ax.axhline(0, color=INK2, lw=1)
    for obs, c, mk in [("full", C_FULL, "o"), ("partial", C_PART, "s")]:
        ax.axhline(curves[obs]["clean"], color=c, lw=1.6, ls=(0, (4, 3)))
        ax.plot(x, curves[obs][key], color=c, lw=1.8, marker=mk, ms=6.5)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(x); ax.set_xlabel("timestep of the fault")
    ax.set_ylim(-1, 5); ax.set_yticks(range(-1, 6))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(labelleft=True)
    ax.set_ylabel("return")
handles = [plt.Line2D([], [], color=C_FULL, marker="o", lw=1.8, ms=6.5),
           plt.Line2D([], [], color=C_PART, marker="s", lw=1.8, ms=6.5),
           plt.Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 3)))]
fig.legend(handles, ["full view", "partial view", "same team, no fault"], loc="upper center",
           ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, 0.005, "Discounted return, γ = 0.99. VDN after 30k training episodes, bag on row 1, 5 seeds per view. "
         f"Partial-view seeds take {', '.join(map(str, curves['partial']['clean_T']))} steps without a fault.",
         fontsize=9, color=INK2, family="sans-serif")
fig.tight_layout(rect=(0, 0.04, 1, 0.9))
for ext in ("png", "pdf"):
    fig.savefig(f"figures/slide_fault_by_step_30k.{ext}", dpi=200)
print("wrote figures/slide_fault_by_step_30k.png and .pdf")
