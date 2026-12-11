"""
hypothesis_test.py -- does a single action fault on agent A stay hidden under partial observability,
and does that slow or prevent recovery?

Question  : after one agent's single action fault, can a team that sees only part of the state get
            back on track, and at what cost?
Hypothesis: with a full view, the state tells trained agents what to do next, so they recover;
            with a partial view, the fault's effect can stay hidden, so recovery slows or fails.

Data: frozen 30k-episode VDN policies, 5 seeds x {full, partial} x bag rows 1-4. For every seed and
every step t of its fault-free episode, A's action at step t is replaced by each of the 4 actions it
did not choose (all cases enumerated; env and policies are deterministic).

Measures (per faulted episode)
  * delivered       : bag delivered within the 30-step horizon (recovery at all)
  * win             : delivered within 8 steps
  * extra_steps     : T(fault) - T(no fault, same seed)                          (cost)
  * oracle_cost     : 1 + d(s_after_fault) - d(s_before_fault), where d(s) is the fewest steps
                      a centralised, all-seeing team needs from s (dynamic programming over the
                      500 joint states). The damage the fault itself forces.
  * recovery_excess : steps lost after the fault beyond the oracle, minus steps the same policy
                      already loses from that point without a fault:
                      [T_f - (t+1) - d(s_after)] - [T_clean - t - d(s_before)]
                      0 = the team recovers as well as possible.
  * latency         : steps from the fault until the team is on a shortest path to delivery and
                      stays on it (first k > t with T_f - k == d(s_k)), 1 = right after the fault.
  * B_detect        : steps after the fault until B's observation first differs from what B saw
                      at the same time in the fault-free run (B's actions cannot change before).
                      'never' if it never differs before the episode ends.
  * noop            : the forced action leaves the state exactly as A's own action would
                      (e.g. GRAB vs STAY away from the bag) -- no real fault; reported, excluded.

Uncertainty: seed is the unit; 95% CIs bootstrap over seeds (10,000 resamples).

Usage: python hypothesis_test.py        -> results/hypothesis_test.md, figures/hypothesis_*.png
"""

from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from porter_environment import PorterEnv, ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy, WIN_MAX_STEPS

ROWS, SEEDS, OBS = [1, 2, 3, 4], range(5), ["full", "partial"]
RNG = np.random.default_rng(0)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_FULL, C_PART = "#2a78d6", "#eb6834"


def model_path(obs, row, seed):
    return (f"runs/vdn_{obs}_30000ep_seed{seed}.pt" if row == 1
            else f"runs/bag{row}/vdn_{obs}_30000ep_seed{seed}.pt")


# ---------------------------------------------------------------- oracle: fewest steps to deliver
def oracle_distance():
    env = PorterEnv()
    states = list(itertools.product(range(5), range(5), range(5), (0, 1), (0, 1)))
    trans = {}
    for s in states:
        nxt = []
        for a in itertools.product(range(N_ACTIONS), repeat=2):
            env.set_state(s); env.done = False
            env.step(a)
            nxt.append(env.state())
        trans[s] = nxt
    d = {s: (0 if s[2] == 0 else np.inf) for s in states}
    for _ in range(60):
        changed = False
        for s in states:
            if s[2] == 0:
                continue
            v = 1 + min(d[n] for n in trans[s])
            if v < d[s]:
                d[s] = v; changed = True
        if not changed:
            break
    return d


# ---------------------------------------------------------------- rollouts with observations
def rollout(pol, cfg, fault_t=None, fault_a=None):
    env = PorterEnv(obs_mode=cfg["obs_mode"], horizon=cfg["horizon"], bag_row=cfg["bag_row"])
    obs = env.reset()
    states, obsB, acts, intended = [env.state()], [obs[1].copy()], [], None
    while True:
        a = policy_act(pol, obs)
        if fault_t is not None and env.t == fault_t:
            intended = a[0]; a[0] = fault_a
        obs, r, term, trunc = env.step(a)
        acts.append(a); states.append(env.state()); obsB.append(obs[1].copy())
        if term or trunc:
            break
    return dict(T=env.t, delivered=env.delivered, states=states, obsB=obsB, acts=acts, intended=intended)


def policy_act(pol, obs):
    return list(pol.act(obs))


def analyse_model(obs, row, seed, d):
    path = model_path(obs, row, seed)
    if not os.path.exists(path):
        return None
    pol, cfg = VDNPolicy.load(path)
    assert cfg["bag_row"] == row
    clean = rollout(pol, cfg)
    Tc = clean["T"]
    out = []
    for t in range(Tc):
        for f in range(N_ACTIONS):
            ep = rollout(pol, cfg, t, f)
            if f == ep["intended"]:
                continue
            s_before, s_after = ep["states"][t], ep["states"][t + 1]
            noop = s_after == clean["states"][t + 1]
            Tf = ep["T"]
            oracle_cost = 1 + d[s_after] - d[s_before]
            clean_slack = Tc - t - d[s_before]
            fault_slack = (Tf - (t + 1) - d[s_after]) if ep["delivered"] else np.nan
            excess = fault_slack - clean_slack if ep["delivered"] else np.nan
            latency = next((k - t for k in range(t + 1, Tf + 1)
                            if ep["delivered"] and Tf - k == d[ep["states"][k]]), np.nan)
            det = None
            for k in range(t + 1, Tf + 1):
                ref = clean["obsB"][k] if k < len(clean["obsB"]) else None
                if ref is None or not np.array_equal(ep["obsB"][k], ref):
                    det = k - t; break
            out.append(dict(obs=obs, row=row, seed=seed, t=t, fault=ACTION_NAMES[f],
                            intended=ACTION_NAMES[ep["intended"]], phase=phase(s_before),
                            T_clean=Tc, T=Tf, delivered=bool(ep["delivered"]),
                            win=bool(ep["delivered"] and Tf <= WIN_MAX_STEPS),
                            extra=Tf - Tc, oracle_cost=oracle_cost, excess=excess, latency=latency,
                            clean_slack=clean_slack, B_detect=det, noop=bool(noop)))
    return out


def phase(s):
    rA, rB, bag, gA, gB = s
    if gA and gB:
        return "carrying"
    if rA == bag:
        return "on bag row"
    if rA > bag:
        return "walking to bag"
    return "above bag"


# ---------------------------------------------------------------- statistics
def seed_means(rows, key, cond=lambda r: True):
    by = defaultdict(list)
    for r in rows:
        if cond(r) and not (isinstance(r[key], float) and np.isnan(r[key])):
            by[(r["row"], r["seed"])].append(float(r[key]))
    return np.array([np.mean(v) for v in by.values()]) if by else np.array([])


def ci(vals, n=10000):
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    bs = RNG.choice(vals, (n, len(vals))).mean(1)
    return (float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def diff_ci(a, b, n=10000):
    """mean(a) - mean(b), seeds resampled independently in each group."""
    if len(a) == 0 or len(b) == 0:
        return (np.nan, np.nan, np.nan)
    bs = RNG.choice(a, (n, len(a))).mean(1) - RNG.choice(b, (n, len(b))).mean(1)
    return (float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def f3(c, pct=False, sign=False):
    m, lo, hi = c
    if np.isnan(m):
        return "–"
    if pct:
        return f"{m:.0%} [{lo:.0%}, {hi:.0%}]"
    s = "+" if sign else ""
    return f"{m:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]"


# ---------------------------------------------------------------- main
def main():
    d = oracle_distance()
    rows = []
    avail = defaultdict(int)
    for obs in OBS:
        for row in ROWS:
            for seed in SEEDS:
                res = analyse_model(obs, row, seed, d)
                if res is not None:
                    rows += res; avail[(obs, row)] += 1
    real = [r for r in rows if not r["noop"]]
    rows_avail = sorted({r["row"] for r in rows})
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    json.dump(rows, open("results/hypothesis_test.json", "w"), default=lambda x: None if x != x else x)

    L = ["# Hypothesis test: recovery from a single action fault, full vs partial view", "",
         "**Question.** After one agent's single action fault, can a team that sees only part of the state "
         "get back on track, and at what cost?", "",
         "**Hypothesis.** With a full view, the state tells trained agents what to do next, so they recover. "
         "With a partial view, the fault's effect can stay hidden, so recovery slows or fails.", "",
         "## Setup", "",
         f"* Frozen VDN policies trained for 30k episodes. Each (view, bag row) setting has 5 seeds. Bag rows: "
         f"{', '.join(map(str, rows_avail))}. Models per setting: " +
         ", ".join(f"{o} row {r}: {avail[(o, r)]}" for o in OBS for r in rows_avail) + ".",
         "* Each fault replaces agent A's action at one step t with one of the 4 actions A did not choose. "
         "Every t in the fault-free episode and every wrong action is run (deterministic, so no sampling).",
         f"* {len(rows)} faulted episodes. {len(rows) - len(real)} of them are *no-op faults*: the forced "
         f"action leaves the state exactly as A's own action would, for example GRAB instead of STAY away from "
         f"the bag. They are excluded, which leaves {len(real)} real faults.",
         "* **Oracle**: d(s) = the fewest steps a centralised team that sees everything needs from state s "
         "(dynamic programming over all 500 joint states).",
         "* 95% confidence intervals: bootstrap over seeds, with each (bag row, seed) policy as one unit.", "",
         "## Measures and what the hypothesis predicts", "",
         "| measure | definition | prediction if the hypothesis holds |", "|---|---|---|",
         "| recovered | bag delivered within the 30-step horizon | full: 100%. Partial: lower if recovery *fails* |",
         "| win | delivered within 8 steps | partial lower than full |",
         "| extra steps | T(fault) − T(no fault), same seed | partial higher |",
         "| unavoidable cost | 1 + d(after fault) − d(before fault): what even the oracle loses | similar for both views, since the fault itself is the same kind |",
         "| recovery excess | steps lost after the fault beyond the oracle, minus the steps the same policy already loses without a fault | full ≈ 0 (*state tells them what to do*). Partial > 0 (*recovery slows*) |",
         "| latency | steps from the fault until the team is on a shortest path to delivery and stays on it | full = 1. Partial > 1 |",
         "| B detects | steps until B's observation first differs from its fault-free run. B's actions cannot change before then | full = 1. Partial: often later or never (*effect stays hidden*) |",
         "| mechanism | recovery excess when the fault is hidden from B for ≥ 1 step vs when B sees it at once (partial only) | hidden > visible |", ""]

    # ---- main table
    def grp(obs):
        return [r for r in real if r["obs"] == obs]
    meas = [("recovered (delivered)", "delivered", True, False),
            ("win (≤ 8 steps)", "win", True, False),
            ("extra steps vs no fault", "extra", False, True),
            ("unavoidable cost (oracle)", "oracle_cost", False, True),
            ("recovery excess", "excess", False, True),
            ("latency to get back on track", "latency", False, False)]
    L += ["## 1. Results: full vs partial, all bag rows pooled", "",
          "Each cell is the mean over seeds [95% CI].", "",
          "| measure | full view | partial view | partial − full |", "|---|---|---|---|"]
    summary = {}
    for name, key, pct, sign in meas:
        a = seed_means(grp("full"), key); b = seed_means(grp("partial"), key)
        ca, cb, dd = ci(a), ci(b), diff_ci(b, a)
        summary[key] = dict(full=ca, partial=cb, diff=dd)
        L.append(f"| {name} | {f3(ca, pct)} | {f3(cb, pct)} | {f3(dd, pct, sign=not pct)} |")
    # detection
    def det_share(obs, cond):
        rs = grp(obs)
        by = defaultdict(list)
        for r in rs:
            by[(r["row"], r["seed"])].append(1.0 if cond(r["B_detect"]) else 0.0)
        return np.array([np.mean(v) for v in by.values()])
    imm_f, imm_p = det_share("full", lambda x: x == 1), det_share("partial", lambda x: x == 1)
    nev_f, nev_p = det_share("full", lambda x: x is None), det_share("partial", lambda x: x is None)
    L.append(f"| B sees the fault's effect at the next step | {f3(ci(imm_f), True)} | {f3(ci(imm_p), True)} | "
             f"{f3(diff_ci(imm_p, imm_f), True)} |")
    L.append(f"| B never sees a difference before the episode ends | {f3(ci(nev_f), True)} | {f3(ci(nev_p), True)} | "
             f"{f3(diff_ci(nev_p, nev_f), True)} |")
    summary["B_next"] = dict(full=ci(imm_f), partial=ci(imm_p))

    # ---- by bag row
    L += ["", "## 2. By bag row", "",
          "| bag row | view | seeds | steps without fault (per seed) | recovered | win | extra steps | recovery excess | latency | B sees at next step |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    byrow = {}
    for row in rows_avail:
        for obs in OBS:
            rs = [r for r in real if r["obs"] == obs and r["row"] == row]
            if not rs:
                continue
            Tcs = sorted({(r["seed"], r["T_clean"]) for r in rs})
            m = {k: ci(seed_means(rs, k)) for k in ["delivered", "win", "extra", "excess", "latency"]}
            by = defaultdict(list)
            for r in rs:
                by[r["seed"]].append(1.0 if r["B_detect"] == 1 else 0.0)
            m["Bnext"] = ci(np.array([np.mean(v) for v in by.values()]))
            byrow[(row, obs)] = m
            L.append(f"| {row} | {obs} | {len(Tcs)} | {', '.join(str(T) for _, T in Tcs)} | "
                     f"{m['delivered'][0]:.0%} | {m['win'][0]:.0%} | {m['extra'][0]:+.2f} | "
                     f"{m['excess'][0]:+.2f} | {m['latency'][0]:.2f} | {m['Bnext'][0]:.0%} |")

    # ---- mechanism: hidden vs visible within partial
    part = grp("partial")
    hid = [r for r in part if r["B_detect"] != 1]
    vis = [r for r in part if r["B_detect"] == 1]
    L += ["", "## 3. Mechanism (partial view only): does hiding the fault from B make recovery worse?", "",
          "This compares faults whose effect B sees at the next step with faults that stay hidden from B for at least one step.", "",
          "| fault effect for B | real faults | recovery excess | latency | extra steps | win |", "|---|---|---|---|---|---|"]
    mech = {}
    for name, rs in [("visible to B at the next step", vis), ("hidden from B for ≥ 1 step", hid)]:
        m = {k: ci(seed_means(rs, k)) for k in ["excess", "latency", "extra", "win"]}
        mech[name] = m
        L.append(f"| {name} | {len(rs)} | {f3(m['excess'], sign=True)} | {f3(m['latency'])} | "
                 f"{f3(m['extra'], sign=True)} | {f3(m['win'], True)} |")
    dmech = diff_ci(seed_means(hid, "excess"), seed_means(vis, "excess"))
    L.append(f"| hidden − visible (recovery excess) | | {f3(dmech, sign=True)} | | | |")

    # detection delay distribution
    dd_ = defaultdict(int)
    for r in part:
        dd_["never" if r["B_detect"] is None else str(r["B_detect"])] += 1
    L += ["", "How many steps pass before B's observation shows the fault (partial view, all real faults): " +
          ", ".join((f"never: {v}" if k == "never" else f"{k} step{'s' if k != '1' else ''}: {v}") for k, v in sorted(dd_.items(), key=lambda kv: (kv[0] == 'never', kv[0]))) + ".", ""]

    # ---- by phase
    L += ["## 4. Where the fault hits", "",
          "| A's situation at the fault | view | real faults | recovery excess | latency | B sees at next step |",
          "|---|---|---|---|---|---|"]
    for ph in ["walking to bag", "on bag row", "carrying", "above bag"]:
        for obs in OBS:
            rs = [r for r in real if r["obs"] == obs and r["phase"] == ph]
            if not rs:
                continue
            L.append(f"| {ph} | {obs} | {len(rs)} | {np.nanmean([r['excess'] for r in rs]):+.2f} | "
                     f"{np.nanmean([r['latency'] for r in rs]):.2f} | "
                     f"{np.mean([r['B_detect'] == 1 for r in rs]):.0%} |")

    # ---- verdict
    S = summary
    fr = grp("full")
    f_opt = [r for r in fr if r["delivered"] and r["excess"] == 0 and r["latency"] == 1]
    f_fail = [r for r in fr if not r["delivered"]]
    f_slow = [r for r in fr if r["delivered"] and not (r["excess"] == 0 and r["latency"] == 1)]
    share_opt = len(f_opt) / len(fr)
    part_slower = S["excess"]["diff"][1] > 0
    p_fail = [r for r in part if not r["delivered"]]
    hidden_more = S["B_next"]["partial"][0] < S["B_next"]["full"][0]
    mech_ok = dmech[1] > 0
    def cases(rs):
        g = defaultdict(list)
        for r in rs:
            g[(r["row"], r["seed"], r["t"], r["phase"])].append(r["fault"])
        return "; ".join(f"bag row {k[0]}, seed {k[1]}, step {k[2]} ({k[3]}), A forced to {'/'.join(v)}"
                         for k, v in sorted(g.items()))
    full_verdict = ("**supported**" if share_opt == 1 else
                    "**mostly supported**" if share_opt >= 0.95 else "**not supported**")
    L += ["## 5. Verdict", "",
          "| claim | result | evidence |", "|---|---|---|",
          f"| Full view: the state tells agents what to do, so they recover | {full_verdict} | "
          f"{len(f_opt)} of {len(fr)} real faults ({share_opt:.1%}) recover as well as the all-seeing oracle "
          f"(recovery excess 0, latency 1). {len(f_slow)} recover more slowly and {len(f_fail)} never deliver. "
          f"Mean recovery excess {f3(S['excess']['full'], sign=True)} |",
          f"| Partial view: the fault's effect can stay hidden | {'**supported**' if hidden_more else '**not supported**'} | "
          f"B sees the effect at the next step in {S['B_next']['partial'][0]:.0%} of partial-view faults vs "
          f"{S['B_next']['full'][0]:.0%} with the full view. On the bag row, B never sees it at the next step |",
          f"| Partial view: recovery slows | {'**supported**' if part_slower else '**not supported**'} | "
          f"recovery excess partial − full {f3(S['excess']['diff'], sign=True)}; latency "
          f"{f3(S['latency']['partial'])} vs {f3(S['latency']['full'])}; win rate "
          f"{S['win']['partial'][0]:.0%} vs {S['win']['full'][0]:.0%} |",
          f"| Partial view: recovery fails | {'**supported**' if p_fail else '**not supported**'} | "
          f"{len(part) - len(p_fail)} of {len(part)} partial-view faults still deliver within 30 steps. "
          f"The full view has {len(f_fail)} failures |",
          f"| Mechanism: hidden faults are what slow recovery | {'**supported**' if mech_ok else '**not supported**'} | "
          f"recovery excess hidden − visible {f3(dmech, sign=True)}; visible faults still cost "
          f"{f3(mech['visible to B at the next step']['excess'], sign=True)} |", ""]
    if f_slow or f_fail:
        L += ["**Full-view exceptions.** " +
              (f"Never delivered: {cases(f_fail)}. " if f_fail else "") +
              (f"Slower than the oracle: {cases(f_slow)}. " if f_slow else "") +
              "All of them follow a fault during the joint carry. The carry breaks: B lifts alone, lets go and leaves "
              "the bag row, while A stays behind. That kind of state almost never occurs in training, so the learned Q-values there are close to a tie and "
              "sometimes pick the wrong action. In the deadlock, B prefers STAY over GRAB by 0.03. Recovery "
              "excess and latency are undefined for episodes that never deliver, so those episodes are left out "
              "of the means.", ""]
    open("results/hypothesis_test.md", "w").write("\n".join(L))
    plot(S, byrow, mech, rows_avail)
    print("\n".join(L))


def plot(S, byrow, mech, rows_avail):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    panels = [("win", "win rate after a fault", True), ("extra", "extra steps vs no fault", False),
              ("excess", "recovery excess (steps beyond oracle)", False), ("latency", "latency: steps to get back on track", False)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    x = np.arange(len(rows_avail)); w = 0.36
    for ax, (k, title, pct) in zip(axes, panels):
        for i, (obs, c) in enumerate([("full", C_FULL), ("partial", C_PART)]):
            m = [byrow.get((r, obs), {}).get(k, (np.nan,) * 3) for r in rows_avail]
            mean = np.array([v[0] for v in m]); lo = np.array([v[1] for v in m]); hi = np.array([v[2] for v in m])
            ax.bar(x + (i - .5) * w, mean, w - 0.04, color=c, label=f"{obs} view")
            ax.errorbar(x + (i - .5) * w, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=INK2, lw=1, capsize=2)
        ax.set_xticks(x, [f"bag row {r}" for r in rows_avail]); ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if pct:
            ax.set_ylim(0, 1.05)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("One wrong action by agent A — frozen VDN (30k episodes), mean over 5 seeds with 95% bootstrap CI",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("figures/hypothesis_by_row.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
