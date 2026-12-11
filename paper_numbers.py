"""
paper_numbers.py -- every Porter number quoted in the paper, recomputed from the 30k-episode runs.

Uses results/hypothesis_test.json (real faults: A's action replaced by one of the 4 actions it did not
choose, no-op faults excluded) plus fresh rollouts for the teammate-uncertainty analysis.

Writes results/paper_numbers.json, results/paper_numbers.md, figures/paper_fig7_porter_rows.png,
figures/paper_fig8_uncertainty.png
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from porter_environment import PorterEnv, ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy
from hypothesis_test import model_path, oracle_distance, ci, seed_means

R = json.load(open("results/hypothesis_test.json"))
real = [r for r in R if not r["noop"]]
D = oracle_distance()
out, L = {}, ["# Porter numbers for the paper (30k-episode VDN, 5 pairs per view and bag row)", ""]


def nanmean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ counts, bag row 1
L += ["## Counts, bag row 1", ""]
for obs in ["full", "partial"]:
    allw = [r for r in R if r["obs"] == obs and r["row"] == 1]
    rr = [r for r in allw if not r["noop"]]
    L.append(f"* {obs}: {len(allw)} wrong-action fault runs ({len(allw) - len(rr)} no-op), "
             f"{sum(r['delivered'] for r in allw)} delivered; no-fault lengths "
             f"{sorted({(r['seed'], r['T_clean']) for r in allw})}")
    out[f"count_row1_{obs}"] = dict(all=len(allw), real=len(rr), delivered=sum(r["delivered"] for r in allw))

# ------------------------------------------------------------------ Table 3
L += ["", "## Table 3: mean over seeds of per-seed means (real faults)", "",
      "| bag | extra Δ full | extra Δ partial | excess E full | excess E partial | latency L full | latency L partial | full Δ, delivered only |",
      "|---|---|---|---|---|---|---|---|"]
t3 = {}
for row in [1, 2, 3, 4]:
    v = {}
    for obs in ["full", "partial"]:
        rs = [r for r in real if r["obs"] == obs and r["row"] == row]
        for k in ["extra", "excess", "latency"]:
            v[(k, obs)] = ci(seed_means(rs, k))[0]
    full_del = [r for r in real if r["obs"] == "full" and r["row"] == row and r["delivered"]]
    v["full_extra_delivered"] = ci(seed_means(full_del, "extra"))[0]
    t3[row] = {("_".join(k) if isinstance(k, tuple) else k): val for k, val in v.items()}
    L.append(f"| row {row} | {v[('extra', 'full')]:.2f} | {v[('extra', 'partial')]:.2f} | {v[('excess', 'full')]:.2f} | "
             f"{v[('excess', 'partial')]:.2f} | {v[('latency', 'full')]:.2f} | {v[('latency', 'partial')]:.2f} | "
             f"{v['full_extra_delivered']:.2f} |")
out["table3"] = t3

# ------------------------------------------------------------------ Table 4: by phase
PH = {"walking to bag": "Walk", "on bag row": "Grab", "carrying": "Push", "above bag": "Above bag"}
L += ["", "## Table 4: mean extra steps by what A was doing (real faults, pooled over seeds)", "",
      "| bag row | view | Walk (n) | Grab (n) | Push (n) |", "|---|---|---|---|---|"]
t4 = {}
for row in [1, 2, 3, 4]:
    for obs in ["full", "partial"]:
        cells = []
        for ph in ["walking to bag", "on bag row", "carrying"]:
            rs = [r for r in real if r["obs"] == obs and r["row"] == row and r["phase"] == ph]
            m = float(np.mean([r["extra"] for r in rs])) if rs else float("nan")
            t4[f"{row}_{obs}_{PH[ph]}"] = (m, len(rs))
            cells.append(f"{m:.2f} ({len(rs)})" if rs else "–")
        L.append(f"| {row} | {obs} | " + " | ".join(cells) + " |")
out["table4"] = t4


# ------------------------------------------------------------------ teammate uncertainty U (partial view)
def rollout(pol, cfg, ft=None, fa=None):
    env = PorterEnv(obs_mode="partial", horizon=cfg["horizon"], bag_row=cfg["bag_row"])
    obs = env.reset()
    S, OB, A = [env.state()], [tuple(obs[1].astype(int))], []
    intended = None
    while True:
        a = list(pol.act(obs))
        if ft is not None and env.t == ft:
            intended = a[0]; a[0] = fa
        obs, r, te, tr = env.step(a)
        A.append(a); S.append(env.state()); OB.append(tuple(obs[1].astype(int)))
        if te or tr:
            break
    return dict(T=env.t, delivered=env.delivered, S=S, OB=OB, A=A, intended=intended)


def b_added_delay(ep):
    """B lengthens the shortest remaining path: given A's actual action, some other B action would
    have left a state with a smaller oracle distance than the one B chose."""
    env = PorterEnv(obs_mode="partial")
    for k, (aA, aB) in enumerate(ep["A"]):
        s = ep["S"][k]
        if s[2] == 0:
            break
        best = []
        for b in range(N_ACTIONS):
            env.set_state(s); env.done = False
            env.step([aA, b]); best.append(D[env.state()])
        if D[ep["S"][k + 1]] > min(best):
            return True
    return False


def entropy(counter):
    n = sum(counter.values())
    p = np.array([c / n for c in counter.values()])
    return float(-(p * np.log2(p)).sum())


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float); order = v.argsort(); r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for val in np.unique(v):                       # average ranks for ties
            idx = v == val; r[idx] = r[idx].mean()
        return r
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


unc = []
for row in [1, 2, 3, 4]:
    for seed in range(5):
        pol, cfg = VDNPolicy.load(model_path("partial", row, seed))
        clean = rollout(pol, cfg)
        runs = []
        for t in range(clean["T"]):
            for f in range(N_ACTIONS):
                ep = rollout(pol, cfg, t, f)
                if f == ep["intended"]:
                    continue
                runs.append((t, f, ep))
        # p(z | o_B) from every step of every single-fault run of this pair
        table = defaultdict(Counter)
        for _, _, ep in runs:
            for s, ob in zip(ep["S"], ep["OB"]):
                table[ob][(s[0], s[3])] += 1
        for t, f, ep in runs:
            noop = ep["S"][t + 1] == clean["S"][t + 1]
            if noop:
                continue
            U = entropy(table[ep["OB"][t + 1]])
            s0 = clean["S"][t]
            ph = ("carrying" if s0[3] and s0[4] else "on bag row" if s0[0] == s0[2]
                  else "walking to bag" if s0[0] > s0[2] else "above bag")
            unc.append(dict(row=row, seed=seed, t=t, fault=ACTION_NAMES[f], U=U, phase=ph,
                            extra=ep["T"] - clean["T"], delivered=ep["delivered"],
                            b_delay=b_added_delay(ep)))
json.dump(unc, open("results/paper_uncertainty.json", "w"))

L += ["", "## Teammate uncertainty U (partial view, real faults)", "",
      "U = entropy of A's (row, grip) given B's full observation (clock included) at step τ+1, "
      "with p(z | o_B) pooled over every step of every single-fault run of the same pair.", "",
      "B added delay = at some step, given A's actual action, a different action by B would have left the "
      "team closer to delivery (smaller oracle distance) than the action B took.", "",
      "| bag row | U group | faults | mean extra steps | B added delay |", "|---|---|---|---|---|"]
fig8 = {}
for row in [1, 2, 3, 4]:
    rs = [u for u in unc if u["row"] == row]
    for name, cond in [("0 bits (B knows)", lambda u: u < 1e-9), ("0–1 bit", lambda u: 1e-9 <= u <= 1 + 1e-9),
                       ("over 1 bit", lambda u: u > 1 + 1e-9)]:
        g = [u for u in rs if cond(u["U"])]
        m = float(np.mean([u["extra"] for u in g])) if g else float("nan")
        bd = float(np.mean([u["b_delay"] for u in g])) if g else float("nan")
        fig8[(row, name)] = (m, len(g), bd)
        L.append(f"| {row} | {name} | {len(g)} | {m:.2f} | {bd:.0%} |" if g else f"| {row} | {name} | 0 | – | – |")
    rho = spearman([u["U"] for u in rs], [u["extra"] for u in rs])
    out[f"spearman_row{row}"] = rho
    L.append(f"| {row} | Spearman ρ(U, extra steps) | {len(rs)} | {rho:+.2f} | |")

L += ["", "## Same fault step while A walks (bag row 1 and 2): U = 0 vs U > 0", "",
      "| bag row | step | U = 0: faults, mean extra | U > 0: faults, mean extra |", "|---|---|---|---|"]
fig8b = {}
for row in [1, 2]:
    for t in range(0, 4):
        g = [u for u in unc if u["row"] == row and u["t"] == t and u["phase"] == "walking to bag"]
        if not g:
            continue
        z = [u["extra"] for u in g if u["U"] < 1e-9]; p = [u["extra"] for u in g if u["U"] >= 1e-9]
        fig8b[(row, t)] = (float(np.mean(z)) if z else float("nan"), len(z),
                           float(np.mean(p)) if p else float("nan"), len(p))
        L.append(f"| {row} | {t} | {len(z)}, {np.mean(z):.2f} | {len(p)}, {np.mean(p):.2f} |"
                 if z and p else f"| {row} | {t} | {len(z)}, {np.mean(z) if z else float('nan'):.2f} | "
                                 f"{len(p)}, {np.mean(p) if p else float('nan'):.2f} |")

out["fig8"] = {f"{k[0]}|{k[1]}": v for k, v in fig8.items()}
out["fig8b"] = {f"{k[0]}|{k[1]}": v for k, v in fig8b.items()}
json.dump(out, open("results/paper_numbers.json", "w"), indent=1)
open("results/paper_numbers.md", "w").write("\n".join(L))
print("\n".join(L))

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
C_FULL, C_PART, GRID, INK2 = "#2a78d6", "#eb6834", "#e4e3df", "#52514e"

# Figure 7: three panels with 95% bootstrap CI over the 5 pairs
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
x = np.arange(4); w = 0.36
for ax, (k, title) in zip(axes, [("extra", "extra steps vs no fault"),
                                 ("excess", "recovery excess $E$ (steps beyond oracle)"),
                                 ("latency", "recovery latency $L$ (steps)")]):
    for i, (obs, c) in enumerate([("full", C_FULL), ("partial", C_PART)]):
        cs = [ci(seed_means([r for r in real if r["obs"] == obs and r["row"] == row and r["delivered"]], k))
              for row in [1, 2, 3, 4]]                      # never-delivered episodes excluded, as for E and L
        m = np.array([v[0] for v in cs]); lo = np.array([v[1] for v in cs]); hi = np.array([v[2] for v in cs])
        ax.bar(x + (i - .5) * w, m, w - .04, color=c, label=f"{obs} view")
        ax.errorbar(x + (i - .5) * w, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK2, lw=1, capsize=2)
    ax.set_xticks(x, [f"bag row {r}" for r in [1, 2, 3, 4]]); ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("figures/paper_fig7_porter_rows.png", dpi=200); fig.savefig("figures/paper_fig7_porter_rows.pdf")
plt.close(fig)

# Figure 8: (a) extra steps by U group for bag rows 1, 2; (b) same step while A walks, bag row 1
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
groups = ["0 bits (B knows)", "0–1 bit", "over 1 bit"]
for i, (row, c) in enumerate([(1, "#3a3a3a"), (2, "#b5b5b5")]):
    vals = [fig8[(row, g)][0] for g in groups]
    bars = axes[0].bar(np.arange(3) + (i - .5) * .38, vals, .36, color=c, label=f"bag on row {row}")
    for b, v, g in zip(bars, vals, groups):
        if not np.isnan(v):
            axes[0].text(b.get_x() + b.get_width() / 2, v + .05, f"{v:.2f}\n(n={fig8[(row, g)][1]})",
                         ha="center", va="bottom", fontsize=8)
axes[0].set_xticks(range(3), groups); axes[0].set_ylabel("extra steps to deliver")
axes[0].set_title("(a) by B's uncertainty $U$ after the fault", fontsize=11); axes[0].legend(frameon=False, fontsize=9)
steps = sorted(t for (r, t) in fig8b if r == 1)
for i, (lab, idx, c, hatch) in enumerate([("B knows where A is ($U=0$)", 0, "#f4c7b4", None),
                                          ("B uncertain ($U>0$)", 2, C_PART, "////")]):
    vals = [fig8b[(1, t)][idx] for t in steps]; ns = [fig8b[(1, t)][idx + 1] for t in steps]
    bars = axes[1].bar(np.arange(len(steps)) + (i - .5) * .38, np.nan_to_num(vals), .36, color=c,
                       hatch=hatch, edgecolor="white" if hatch else None, label=lab)
    for b, v, n in zip(bars, vals, ns):
        axes[1].text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + .05,
                     "–" if np.isnan(v) else f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=8)
axes[1].set_xticks(range(len(steps)), [f"step {t}" for t in steps]); axes[1].set_xlabel("timestep of the fault")
axes[1].set_title("(b) same timestep, while A walks (bag row 1)", fontsize=11); axes[1].legend(frameon=False, fontsize=9)
for ax in axes:
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_ylim(0, max(ax.get_ylim()[1], 4.6))
fig.tight_layout()
fig.savefig("figures/paper_fig8_uncertainty.png", dpi=200); fig.savefig("figures/paper_fig8_uncertainty.pdf")
plt.close(fig)
print("figures written")
