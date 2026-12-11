"""
fault_by_timestep.py -- return when a one-step fault hits agent A at each separate time step.

Bag starts on row 1 (bag_row = 1). Policies are frozen and greedy.
For every fault step t (one experiment per t, the fault happens ONLY at step t):

  random fault     : A's action at step t is replaced by an action drawn uniformly from all
                     5 actions (it can coincide with A's own choice). Because env and policy are
                     deterministic, the expected return is computed exactly as the mean over the
                     5 possible replacements -- no sampling noise.
                     A Monte Carlo check with --mc N samples is also reported.
  worst-case fault : the replacement (among the 4 actions A did NOT choose) that gives the
                     LOWEST return, i.e. an adversarial one-step fault.

Reported per configuration (obs mode x training episodes), averaged over the 5 seeds:
  mean return, mean discounted return (gamma 0.99), win rate (delivered in <= 8 steps)

Usage: python fault_by_timestep.py [--bag-row 1] [--mc 1000]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from porter_environment import ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy, WIN_MAX_STEPS
from evaluate_faults import run_episode

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_CLEAN, C_RAND, C_WORST = "#52514e", "#2a78d6", "#eb6834"
MAX_T = WIN_MAX_STEPS            # fault steps 0..7: every step inside the 8-step win window

PHASES = ["walking, 2+ rows below the bag", "one row below the bag",
          "on the bag row, not both holding", "both holding (carry next)", "other (above the bag)"]


def phase_of(state):
    """Where agent A is, relative to the bag, at the moment the fault hits."""
    rA, rB, bag, gA, gB = state
    if gA and gB:
        return PHASES[3]
    if rA == bag:
        return PHASES[2]
    if rA == bag + 1:
        return PHASES[1]
    if rA > bag + 1:
        return PHASES[0]
    return PHASES[4]


def per_model(path, bag_row, mc, rng):
    pol, cfg = VDNPolicy.load(path)
    cfg = dict(cfg, bag_row=bag_row)
    clean = run_episode(pol, cfg, record=True)
    trace = clean.pop("trace")
    out = dict(seed=cfg["seed"], obs=cfg["obs_mode"], eps=cfg["episodes"], clean=clean, steps={})
    for t in range(MAX_T):
        if t >= clean["T"]:
            continue                                   # episode already over: no step t to fault
        res = [run_episode(pol, cfg, t, f) for f in range(N_ACTIONS)]
        intended = res[0]["intended_at_fault"]
        wrong = [r for f, r in enumerate(res) if f != intended]
        worst = min(wrong, key=lambda r: (r["ret"], -r["T"]))
        worst_as = [ACTION_NAMES[f] for f, r in enumerate(res)
                    if f != intended and r["ret"] == worst["ret"]]
        d = dict(intended=ACTION_NAMES[intended],
                 state=trace[t]["state"], phase=phase_of(trace[t]["state"]),
                 rand_extra=float(np.mean([r["T"] for r in res])) - clean["T"],
                 worst_extra=worst["T"] - clean["T"],
                 rand_ret=float(np.mean([r["ret"] for r in res])),
                 rand_disc=float(np.mean([r["disc_ret"] for r in res])),
                 rand_win=float(np.mean([r["win"] for r in res])),
                 worst_ret=worst["ret"], worst_disc=worst["disc_ret"], worst_win=float(worst["win"]),
                 worst_T=worst["T"], worst_actions=worst_as,
                 per_action={ACTION_NAMES[f]: dict(T=r["T"], ret=r["ret"], win=r["win"])
                             for f, r in enumerate(res)})
        if mc:
            samples = rng.integers(0, N_ACTIONS, mc)
            d["mc_ret"] = float(np.mean([res[f]["ret"] for f in samples]))
            d["mc_win"] = float(np.mean([res[f]["win"] for f in samples]))
        out["steps"][t] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--bag-row", type=int, default=1)
    ap.add_argument("--mc", type=int, default=1000, help="Monte Carlo samples per step for the random fault")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

    models = [per_model(p, a.bag_row, a.mc, rng) for p in sorted(glob.glob(os.path.join(a.runs, "*.pt")))]
    groups = defaultdict(list)
    for m in models:
        groups[(m["obs"], m["eps"])].append(m)

    L = [f"# Return when agent A's action is faulted at one time step (bag on row {a.bag_row})", "",
         "Each row is a separate experiment: the fault happens **only** at step t, and the policies are frozen.",
         "",
         "* **random fault**: A's action is replaced by a uniformly random action (1 of the 5 may equal A's own "
         "choice). Values are the exact expectation over the 5 actions; *MC* is a check from "
         f"{a.mc} random draws per seed.",
         "* **worst-case fault**: the wrong action that gives the lowest return at that step.",
         "* **return** = undiscounted, 10 − T (no-fault optimum +5). **disc.** = discounted with γ = 0.99. "
         f"**win** = delivered in ≤ {WIN_MAX_STEPS} steps. Values are averages over the seeds whose fault-free "
         "episode reaches step t (column *seeds*).", ""]
    summary = {}
    for (obs, eps), ms in sorted(groups.items()):
        key = f"{obs}_{eps}"
        cr = float(np.mean([m["clean"]["ret"] for m in ms]))
        cd = float(np.mean([m["clean"]["disc_ret"] for m in ms]))
        cw = float(np.mean([m["clean"]["win"] for m in ms]))
        L += [f"## obs = {obs}, {eps:,} training episodes", "",
              f"No fault: mean return **{cr:+.2f}**, discounted {cd:.2f}, win rate {cw:.2f} "
              f"(seeds' episode lengths: {', '.join(str(m['clean']['T']) for m in ms)} steps).", "",
              "| fault step t | seeds | A intended (seed 0..4) | random: return | random: disc. | random: win | "
              "random MC: return | worst: return | worst: disc. | worst: win | actions giving the worst return (any seed) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for t in range(MAX_T):
            st = [m["steps"][t] for m in ms if t in m["steps"]]
            if not st:
                continue
            r = dict(t=t, n=len(st),
                     rand_ret=float(np.mean([s["rand_ret"] for s in st])),
                     rand_disc=float(np.mean([s["rand_disc"] for s in st])),
                     rand_win=float(np.mean([s["rand_win"] for s in st])),
                     mc_ret=float(np.mean([s["mc_ret"] for s in st])) if a.mc else None,
                     worst_ret=float(np.mean([s["worst_ret"] for s in st])),
                     worst_disc=float(np.mean([s["worst_disc"] for s in st])),
                     worst_win=float(np.mean([s["worst_win"] for s in st])),
                     worst_min=float(min(s["worst_ret"] for s in st)))
            rows.append(r)
            intended = "/".join(m["steps"][t]["intended"] if t in m["steps"] else "–" for m in ms)
            wa = sorted({a for s in st for a in s["worst_actions"]}, key=ACTION_NAMES.index)
            L.append(f"| {t} | {r['n']} | {intended} | {r['rand_ret']:+.2f} | {r['rand_disc']:.2f} | "
                     f"{r['rand_win']:.2f} | {r['mc_ret']:+.2f} | {r['worst_ret']:+.2f} | {r['worst_disc']:.2f} | "
                     f"{r['worst_win']:.2f} | {', '.join(wa)} |")
        L += ["", "Per seed, worst-case return at each fault step (– = episode already finished):", "",
              "| seed | no fault | " + " | ".join(f"t={t}" for t in range(MAX_T)) + " |",
              "|---|---|" + "---|" * MAX_T]
        for m in ms:
            L.append(f"| {m['seed']} | {m['clean']['ret']:+.0f} | " + " | ".join(
                f"{m['steps'][t]['worst_ret']:+.0f}" if t in m["steps"] else "–" for t in range(MAX_T)) + " |")
        L.append("")
        summary[key] = dict(obs=obs, eps=eps, clean_ret=cr, clean_disc=cd, clean_win=cw, rows=rows)

    L += phase_section(groups, a.bag_row, a.runs)

    with open("results/fault_by_timestep.md", "w") as f:
        f.write("\n".join(L))
    with open("results/fault_by_timestep.json", "w") as f:
        json.dump(dict(summary=summary, models=models), f, indent=1, default=str)
    plot(summary, a.bag_row)
    print("\n".join(L))


def fmt_trace(path, bag_row, t, f):
    pol, cfg = VDNPolicy.load(path)
    r = run_episode(pol, dict(cfg, bag_row=bag_row), t, f, record=True)
    lines = ["| step | A | B | state after (row_A, row_B, bag, grip_A, grip_B) |", "|---|---|---|---|"]
    for fr in r["trace"][1:]:
        a, b = (ACTION_NAMES[x] for x in fr["actions"])
        lines.append(f"| {fr['t'] - 1} | {'**' + a + '** (fault)' if fr['fault'] else a} | {b} | {fr['state']} |")
    return r, lines


def phase_section(groups, bag_row, runs):
    keys = sorted(groups)
    L = ["## Why later fault steps cost more: fault cost by where A is", "",
         f"With the bag on row {bag_row}, the agents walk for {4 - bag_row} steps, grab at step {4 - bag_row} "
         f"and carry from step {5 - bag_row}. Later fault steps are therefore the steps on or next to the bag "
         "row. The table measures cost as **extra steps compared with the same seed's fault-free episode**. "
         "Each extra step costs 1 return. This removes the effect of slower seeds, which are the only ones that "
         "reach steps 5–7.", "",
         "| where A is when the fault hits | " + " | ".join(
             f"{o} {e // 1000}k: random / worst (n)" for o, e in keys) + " |",
         "|---|" + "---|" * len(keys)]
    for ph in PHASES:
        cells, any_ = [], False
        for k in keys:
            st = [m["steps"][t] for m in groups[k] for t in m["steps"] if m["steps"][t]["phase"] == ph]
            if st:
                any_ = True
                cells.append(f"+{np.mean([x['rand_extra'] for x in st]):.1f} / "
                             f"+{np.mean([x['worst_extra'] for x in st]):.1f} ({len(st)})")
            else:
                cells.append("–")
        if any_:
            L.append(f"| {ph} | " + " | ".join(cells) + " |")
    L += ["", "*n* = number of (seed, fault step) cases in that phase.", "",
          "**Reading the table**", "",
          "* **The cost mostly grows as A gets closer to the bag**, and is highest when both agents hold the bag. Before the bag, a missed move only puts A one step "
          "behind, and B can wait. On the bag row, a missed grab or lift breaks the joint carry. B's UP becomes "
          "a solo move, and the walk-off rule makes B let go. B then has to come back, grab again and carry. "
          "That is the +3 worst case.",
          "* **The partial view costs more than the full view in every phase, early ones included.** The fault may "
          "happen far from the bag, but its damage plays out on the bag row. Neither agent can see the other "
          "there, so the agents misjudge whether the partner is holding and keep missing each other.", ""]
    examples = [(os.path.join(runs, "vdn_full_30000ep_seed2.pt"), 4, 0,
                 "Full view, fault on the lift (step 4, A forced to STAY)"),
                (os.path.join(runs, "vdn_partial_30000ep_seed2.pt"), 0, 0,
                 "Partial view, fault far from the bag (step 0, A forced to STAY)")]
    for path, t, f, title in examples:
        if not os.path.exists(path):
            continue
        r, lines = fmt_trace(path, bag_row, t, f)
        L += [f"**Example: {title}, {os.path.basename(path)}.** Delivered in {r['T']} steps, return "
              f"{r['ret']:+.0f} ({'win' if r['win'] else 'loss'}).", ""] + lines + [""]
    L += ["In the full-view example, B walks off the bag, comes back and grabs again: 3 extra steps. In the "
          "partial-view example, the fault costs A one row. B reaches the bag first, cannot see that A is "
          "missing, and lifts alone, so it lets go. From step 4 to step 7 each agent grabs just after the "
          "other has left. The episode ends at step 11 instead of 5. With the full view, the same fault costs "
          "1 step, because B sees A and waits.", ""]
    return L


def plot(summary, bag_row):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    keys = sorted(summary, key=lambda k: (summary[k]["obs"], summary[k]["eps"]))
    fig, axes = plt.subplots(2, len(keys), figsize=(3.3 * len(keys), 6.4), sharey="row", squeeze=False)
    for j, k in enumerate(keys):
        s = summary[k]; rows = s["rows"]; t = [r["t"] for r in rows]
        for i, (m_r, m_w, cl, lab) in enumerate([("ret", "ret", s["clean_ret"], "return"),
                                                  ("win", "win", s["clean_win"], "win rate")]):
            ax = axes[i, j]
            ax.axhline(cl, color=C_CLEAN, lw=1.5, ls="--", label="no fault")
            if i == 0:
                ax.axhline(10 - WIN_MAX_STEPS - 1, color=GRID, lw=1)
                ax.text(max(t) + 0.3, 10 - WIN_MAX_STEPS - 0.5, "win needs return ≥ +2", fontsize=7.5,
                        color=INK2, ha="right", va="bottom")
            ax.plot(t, [r[f"rand_{m_r}"] for r in rows], "-o", color=C_RAND, lw=2, ms=6, label="random fault")
            ax.plot(t, [r[f"worst_{m_w}"] for r in rows], "-s", color=C_WORST, lw=2, ms=6, label="worst-case fault")
            ax.set_xticks(t); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"obs={s['obs']}, {s['eps'] // 1000}k episodes", loc="left", fontsize=10)
            if i == 1:
                ax.set_xlabel("fault time step t"); ax.set_ylim(-0.05, 1.05)
            if j == 0:
                ax.set_ylabel(f"mean {lab}")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"One-step fault on agent A at each separate time step — bag on row {bag_row}, "
                 "frozen VDN, mean over 5 seeds", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("figures/fault_by_timestep.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
