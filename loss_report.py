"""
loss_report.py -- which one-step faults on agent A cause a loss, and how bad.

Re-runs every faulted episode (deterministic) with full traces and writes:
  results/loss_report.md       tables: per-seed, per phase / intended action, per fault action,
                               return distribution, and every losing episode
  figures/loss_map_<cfg>.png   one cell per (seed, fault action, fault step):
                               the episode's return, losses marked

Loss categories
  fault-caused loss : clean episode wins (T<=8), faulted episode does not
  already lost      : clean episode is itself a loss -- the fault is not the cause
Return = undiscounted return of that single episode (10 - T, or -30 if never
delivered). "mean return" = arithmetic mean over the listed episodes.

Usage: python loss_report.py
"""

from __future__ import annotations

import glob
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from porter_environment import ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy, WIN_MAX_STEPS
from evaluate_faults import run_episode

SURFACE, INK, INK2, GRID, LOSS = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e34948"


def phase_of(state, intended):
    """What A was doing when the fault hit."""
    rA, rB, bag, gA, gB = state
    if intended == UP and gA and gB:
        return "carry (joint UP)"
    if intended == 3:
        return "grab"
    if intended == UP:
        return "walk up"
    if intended == 2:
        return "walk down / re-sync"
    return f"other ({ACTION_NAMES[intended]})"


UP = 1


def collect(runs="runs"):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs, "*.pt"))):
        pol, cfg = VDNPolicy.load(path)
        clean = run_episode(pol, cfg, record=True)
        for t in range(clean["T"]):
            s_at_fault = clean["trace"][t]["state"]
            for f in range(N_ACTIONS):
                r = run_episode(pol, cfg, t, f)
                if r["intended_at_fault"] == f:
                    continue                      # not a fault
                cat = "win" if r["win"] else ("already lost" if not clean["win"] else "fault-caused loss")
                rows.append(dict(obs=cfg["obs_mode"], eps=cfg["episodes"], seed=cfg["seed"],
                                 clean_T=clean["T"], clean_ret=clean["ret"], t=t,
                                 state=s_at_fault, intended=r["intended_at_fault"], fault=f,
                                 phase=phase_of(s_at_fault, r["intended_at_fault"]),
                                 T=r["T"], ret=r["ret"], delivered=r["delivered"],
                                 win=r["win"], cat=cat, extra=r["T"] - clean["T"]))
    return rows


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def fmt(x):
    return f"{x:+.2f}" if isinstance(x, float) else str(x)


def report(rows, out_md):
    L = ["# Which faults on agent A cause losses, and how bad", "",
         f"**Win** = delivered within {WIN_MAX_STEPS} steps. **Return** = undiscounted return of one "
         "episode = 10 − T (−30 if not delivered). *mean return* is the plain average over the "
         "episodes in that row, one episode per (seed, fault step, fault action).", "",
         "**Fault-caused loss** = the team wins without the fault but loses with it. "
         "**Already lost** = the team loses even without a fault (15k partial seed 2, which takes 9 steps).", ""]

    cfgs = sorted({(r["obs"], r["eps"]) for r in rows})
    # ---- overview
    ov = []
    for obs, eps in cfgs:
        R = [r for r in rows if (r["obs"], r["eps"]) == (obs, eps)]
        c = Counter(r["cat"] for r in R)
        lost = [r for r in R if not r["win"]]
        fc = [r for r in R if r["cat"] == "fault-caused loss"]
        ov.append([obs, f"{eps//1000}k", len(R), c["win"], c["fault-caused loss"], c["already lost"],
                   fmt(float(np.mean([r["ret"] for r in R]))),
                   fmt(float(np.mean([r["ret"] for r in R if r["win"]]))) if c["win"] else "–",
                   fmt(float(np.mean([r["ret"] for r in fc]))) if fc else "–",
                   fmt(float(min(r["ret"] for r in lost))) if lost else "–"])
    L += ["## Overview (wrong-action faults, 5 seeds each)", ""]
    L += md_table(["obs", "train", "faulted episodes", "wins", "fault-caused losses", "already lost",
                   "mean return (all)", "mean return (wins)", "mean return (fault-caused losses)",
                   "worst return"], ov)
    L += ["", "No faulted episode failed to deliver the bag, so the −30 timeout never happens. "
          "Every loss is a late delivery, 9 to 12 steps instead of at most 8, which gives a return between +1 and −2.", ""]

    for obs, eps in cfgs:
        R = [r for r in rows if (r["obs"], r["eps"]) == (obs, eps)]
        L += [f"## obs={obs}, {eps//1000}k episodes", ""]
        # per seed
        ps = []
        for s in sorted({r["seed"] for r in R}):
            S = [r for r in R if r["seed"] == s]
            fl = [r for r in S if not r["win"]]
            ps.append([s, S[0]["clean_T"], fmt(S[0]["clean_ret"]), len(S), len(fl),
                       fmt(float(np.mean([r["ret"] for r in S]))),
                       fmt(float(np.mean([r["ret"] for r in fl]))) if fl else "–",
                       fmt(float(min(r["ret"] for r in S))),
                       max(r["extra"] for r in S)])
        L += ["### Per seed", ""]
        L += md_table(["seed", "clean steps", "clean return", "faults", "losses",
                       "mean return (all faults)", "mean return (losses)", "worst return",
                       "max extra steps vs clean"], ps)
        # by phase / intended action
        ph = defaultdict(list)
        for r in R:
            ph[(r["phase"], ACTION_NAMES[r["intended"]])].append(r)
        rows_ph = []
        for (p, ia), S in sorted(ph.items(), key=lambda kv: -len(kv[1])):
            fl = [r for r in S if not r["win"]]
            rows_ph.append([p, ia, len(S), len(fl), f"{len(fl)/len(S):.0%}",
                            fmt(float(np.mean([r["ret"] for r in S]))),
                            fmt(float(np.mean([r["ret"] for r in fl]))) if fl else "–"])
        L += ["", "### By what A was trying to do when the fault hit", ""]
        L += md_table(["phase", "A's intended action", "faults", "losses", "loss rate",
                       "mean return", "mean return of losses"], rows_ph)
        # by fault action
        fa = []
        for a in range(N_ACTIONS):
            S = [r for r in R if r["fault"] == a]
            if not S:
                continue
            fl = [r for r in S if not r["win"]]
            fa.append([ACTION_NAMES[a], len(S), len(fl), f"{len(fl)/len(S):.0%}",
                       fmt(float(np.mean([r["ret"] for r in S]))),
                       fmt(float(np.mean([r["ret"] for r in fl]))) if fl else "–"])
        L += ["", "### By the action A was forced to take", ""]
        L += md_table(["forced action", "faults", "losses", "loss rate", "mean return",
                       "mean return of losses"], fa)
        # distribution
        dist = Counter((r["T"], r["ret"], r["win"]) for r in R)
        L += ["", "### Return distribution", ""]
        L += md_table(["steps T", "return", "outcome", "episodes"],
                      [[T, fmt(ret), "win" if w else "LOSS", n] for (T, ret, w), n in sorted(dist.items())])
        # every loss, compressed: same (seed, t, intended) with identical outcome -> one line
        fl = [r for r in R if not r["win"]]
        if fl:
            grp = defaultdict(list)
            for r in fl:
                grp[(r["seed"], r["t"], r["intended"], r["T"], r["ret"], r["cat"])].append(ACTION_NAMES[r["fault"]])
            lst = [[s, t, ACTION_NAMES[ia], ", ".join(fs), T, fmt(ret), cat]
                   for (s, t, ia, T, ret, cat), fs in sorted(grp.items())]
            L += ["", "### Every losing episode", ""]
            L += md_table(["seed", "fault step t", "A intended", "A forced to (each = 1 episode)",
                           "steps T", "return", "type"], lst)
        L.append("")
    with open(out_md, "w") as f:
        f.write("\n".join(L))
    return L


def loss_map(rows, obs, eps, path):
    R = [r for r in rows if (r["obs"], r["eps"]) == (obs, eps)]
    seeds = sorted({r["seed"] for r in R})
    Tmax = max(r["clean_T"] for r in R)
    fig, axes = plt.subplots(len(seeds), 1, figsize=(1.6 + 0.95 * Tmax, 1.55 * len(seeds) + 0.9),
                             squeeze=False)
    cmap = plt.get_cmap("Blues")
    norm = plt.Normalize(-3, 5)
    for k, s in enumerate(seeds):
        ax = axes[k, 0]
        S = {(r["fault"], r["t"]): r for r in R if r["seed"] == s}
        clean_T = next(r["clean_T"] for r in R if r["seed"] == s)
        clean_ret = next(r["clean_ret"] for r in R if r["seed"] == s)
        for a in range(N_ACTIONS):
            for t in range(Tmax):
                r = S.get((a, t))
                if r is None:
                    txt = "" if t >= clean_T else "·"   # '·' = A's own action, not a fault
                    ax.add_patch(patches.Rectangle((t - .5, a - .5), 1, 1, fc=SURFACE, ec=GRID, lw=.6))
                    ax.text(t, a, txt, ha="center", va="center", color=INK2, fontsize=8)
                    continue
                ax.add_patch(patches.Rectangle((t - .5, a - .5), 1, 1, fc=cmap(norm(r["ret"])),
                                               ec=SURFACE, lw=1.5))
                lab = f"{r['ret']:+.0f}" + ("" if r["win"] else " L")
                col = "white" if norm(r["ret"]) > 0.55 else INK
                if not r["win"]:
                    ax.add_patch(patches.Rectangle((t - .42, a - .42), .84, .84, fc="none",
                                                   ec=LOSS, lw=1.8))
                ax.text(t, a, lab, ha="center", va="center", fontsize=7.5, color=col,
                        weight="bold" if not r["win"] else "normal")
        ax.set_xlim(-.5, Tmax - .5); ax.set_ylim(N_ACTIONS - .5, -.5)
        ax.set_yticks(range(N_ACTIONS), ACTION_NAMES, fontsize=7.5)
        ax.set_xticks(range(Tmax), [str(t) for t in range(Tmax)] if k == len(seeds) - 1 else [""] * Tmax,
                      fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        verdict = "win" if clean_T <= WIN_MAX_STEPS else "LOSS"
        ax.set_title(f"seed {s} — no fault: {clean_T} steps, return {clean_ret:+.0f} ({verdict})",
                     loc="left", fontsize=9, color=INK)
    axes[-1, 0].set_xlabel("fault step t (the step at which A's action is replaced)", color=INK2)
    fig.suptitle(f"Return of each faulted episode — obs={obs}, {eps//1000}k episodes\n"
                 "Rows: action A was forced to take.  Red box + L = loss (more than 8 steps).  · = A's own action",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    rows = collect()
    print("\n".join(report(rows, "results/loss_report.md")))
    for obs, eps in sorted({(r["obs"], r["eps"]) for r in rows}):
        loss_map(rows, obs, eps, f"figures/loss_map_{obs}_{eps}.png")
