"""
evaluate_faults.py -- evaluate frozen VDN policies with and without a
one-timestep fault injected into agent A's action.

Win rule: the team wins only if it delivers the bag within 8 steps
(T <= 8). Taking more than 8 steps, or never delivering, is a loss.

Fault model: at fault step t_f, agent A's chosen action is replaced by a
fault action f; B and every other step are untouched. Policies are frozen
(no gradient, no updates, greedy). Because PorterEnv and the greedy policies
are deterministic, every (t_f, f) pair has a single outcome, so we enumerate
all of them exactly instead of sampling:

  * wrong-action fault : f ranges over the 4 actions different from the one A
                         intended -- A is guaranteed to do something wrong.
  * random-action fault: f uniform over all 5 actions (a stuck/noisy actuator;
                         1 in 5 times it coincides with the intended action).

t_f ranges over every step of the clean (fault-free) episode, 0..T_clean-1.

Usage:  python evaluate_faults.py --runs runs --out results
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from porter_environment import PorterEnv, ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy, WIN_MAX_STEPS, GAMMA


def run_episode(policy: VDNPolicy, cfg: dict, fault_t: int | None = None,
                fault_action: int | None = None, record: bool = False) -> dict:
    env = PorterEnv(obs_mode=cfg["obs_mode"], horizon=cfg["horizon"], bag_row=cfg["bag_row"])
    obs = env.reset()
    ret, disc = 0.0, 0.0
    intended_at_fault = None
    trace = [dict(t=0, state=env.state(), actions=None, intended=None)] if record else None
    while True:
        acts = policy.act(obs)
        intended = list(acts)
        if fault_t is not None and env.t == fault_t:
            intended_at_fault = acts[0]
            acts[0] = fault_action                # inject fault into agent A only
        r_t = env.t
        obs, r, term, trunc = env.step(acts)
        ret += r
        disc += (GAMMA ** r_t) * r
        if record:
            trace.append(dict(t=env.t, state=env.state(), actions=list(acts),
                              intended=intended, fault=(fault_t == r_t)))
        if term or trunc:
            break
    out = dict(T=env.t, delivered=bool(env.delivered),
               win=bool(env.delivered and env.t <= WIN_MAX_STEPS),
               ret=ret, disc_ret=disc, intended_at_fault=intended_at_fault)
    if record:
        out["trace"] = trace
    return out


def evaluate_model(path: str) -> dict:
    policy, cfg = VDNPolicy.load(path)
    clean = run_episode(policy, cfg)
    faults = []
    for t_f in range(clean["T"]):
        for f in range(N_ACTIONS):
            res = run_episode(policy, cfg, fault_t=t_f, fault_action=f)
            res.update(fault_t=t_f, fault_action=f,
                       wrong=(f != res["intended_at_fault"]))
            faults.append(res)
    return dict(path=path, config=cfg, clean=clean, faults=faults)


def summarise(outcomes: list[dict]) -> dict:
    if not outcomes:
        return {}
    return dict(n=len(outcomes),
                win_rate=float(np.mean([o["win"] for o in outcomes])),
                delivery_rate=float(np.mean([o["delivered"] for o in outcomes])),
                mean_T=float(np.mean([o["T"] for o in outcomes])),
                mean_return=float(np.mean([o["ret"] for o in outcomes])),
                std_return=float(np.std([o["ret"] for o in outcomes])),
                mean_disc_return=float(np.mean([o["disc_ret"] for o in outcomes])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.runs, "*.pt")))
    per_model = [evaluate_model(pth) for pth in paths]

    groups = defaultdict(list)
    for m in per_model:
        c = m["config"]
        groups[(c["obs_mode"], c["episodes"])].append(m)

    summary = {}
    lines = ["# VDN on PorterEnv -- fault injection results", "",
             f"Win = delivered within {WIN_MAX_STEPS} steps. Fault = agent A's action "
             "replaced for exactly one timestep; policies frozen and greedy.", ""]
    for (obs_mode, eps), models in sorted(groups.items()):
        key = f"{obs_mode}_{eps}"
        clean = [m["clean"] for m in models]
        wrong = [f for m in models for f in m["faults"] if f["wrong"]]
        rand = [f for m in models for f in m["faults"]]
        # per-seed wrong-action win rates
        per_seed = [dict(seed=m["config"]["seed"], clean_T=m["clean"]["T"],
                         clean_win=m["clean"]["win"],
                         fault_win_rate=float(np.mean([f["win"] for f in m["faults"] if f["wrong"]])),
                         fault_mean_return=float(np.mean([f["ret"] for f in m["faults"] if f["wrong"]])))
                    for m in models]
        by_t = {t: summarise([f for f in wrong if f["fault_t"] == t])
                for t in sorted({f["fault_t"] for f in wrong})}
        by_a = {ACTION_NAMES[a]: summarise([f for f in wrong if f["fault_action"] == a])
                for a in range(N_ACTIONS)}
        summary[key] = dict(obs_mode=obs_mode, episodes=eps, n_seeds=len(models),
                            clean=summarise(clean), wrong_action_fault=summarise(wrong),
                            random_action_fault=summarise(rand), per_seed=per_seed,
                            by_fault_time=by_t, by_fault_action=by_a)

        s = summary[key]
        lines += [f"## obs={obs_mode}, {eps:,} training episodes ({len(models)} seeds)", "",
                  "| condition | episodes | win rate | delivery rate | mean steps | mean return | mean disc. return (γ=0.99) |",
                  "|---|---|---|---|---|---|---|"]
        for name, k in [("no fault", "clean"), ("wrong-action fault on A", "wrong_action_fault"),
                        ("random-action fault on A", "random_action_fault")]:
            v = s[k]
            lines.append(f"| {name} | {v['n']} | {v['win_rate']:.3f} | {v['delivery_rate']:.3f} | "
                         f"{v['mean_T']:.2f} | {v['mean_return']:.2f} | {v['mean_disc_return']:.2f} |")
        lines += ["", "Per seed (wrong-action fault):", "",
                  "| seed | clean steps | clean win | fault win rate | fault mean return |",
                  "|---|---|---|---|---|"]
        for ps in per_seed:
            lines.append(f"| {ps['seed']} | {ps['clean_T']} | {int(ps['clean_win'])} | "
                         f"{ps['fault_win_rate']:.3f} | {ps['fault_mean_return']:.2f} |")
        lines += ["", "By fault action (wrong-action faults):", "",
                  "| fault action | n | win rate | mean steps | mean return |", "|---|---|---|---|---|"]
        for a, v in by_a.items():
            if v:
                lines.append(f"| {a} | {v['n']} | {v['win_rate']:.3f} | {v['mean_T']:.2f} | {v['mean_return']:.2f} |")
        lines += ["", "By fault time step (wrong-action faults):", "",
                  "| t_fault | n | win rate | mean steps | mean return |", "|---|---|---|---|---|"]
        for t, v in by_t.items():
            lines.append(f"| {t} | {v['n']} | {v['win_rate']:.3f} | {v['mean_T']:.2f} | {v['mean_return']:.2f} |")
        lines.append("")

    with open(os.path.join(args.out, "fault_results.json"), "w") as f:
        json.dump(dict(summary=summary, models=per_model), f, indent=1, default=str)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
