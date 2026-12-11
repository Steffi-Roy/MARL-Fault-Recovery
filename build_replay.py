"""
build_replay.py -- interactive replay viewer for the 30k-episode VDN policies, bag rows 1-4.

Records every evaluation episode of every frozen policy (no fault, plus a one-step fault on
agent A at every step x every action) and writes a single self-contained page:

    figures/replay.html      (open in any browser, no server needed)

Models:  bag row 1 -> runs/vdn_<obs>_30000ep_seed<s>.pt
         bag row r -> runs/bag<r>/vdn_<obs>_30000ep_seed<s>.pt

Usage: python build_replay.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from porter_environment import ACTION_NAMES, N_ACTIONS
from vdn import VDNPolicy, WIN_MAX_STEPS
from evaluate_faults import run_episode

SEEDS = range(5)
OBS = ["full", "partial"]
ROWS = [1, 2, 3, 4]


def model_path(obs, row, seed):
    if row == 1:
        return f"runs/vdn_{obs}_30000ep_seed{seed}.pt"
    return f"runs/bag{row}/vdn_{obs}_30000ep_seed{seed}.pt"


def pack(ep):
    """Compact episode: states, joint actions, intended A action, fault flag."""
    tr = ep["trace"]
    return dict(T=ep["T"], ret=ep["ret"], disc=round(ep["disc_ret"], 3), win=bool(ep["win"]),
                delivered=bool(ep["delivered"]),
                s=[list(f["state"]) for f in tr],
                a=[f["actions"] for f in tr[1:]],
                ia=[f["intended"][0] for f in tr[1:]],
                f=[bool(f.get("fault")) for f in tr[1:]])


def record(obs, row, seed):
    path = model_path(obs, row, seed)
    if not os.path.exists(path):
        return None
    pol, cfg = VDNPolicy.load(path)
    assert cfg["bag_row"] == row, (path, cfg["bag_row"])
    clean = run_episode(pol, cfg, record=True)
    faults = {}
    for t in range(clean["T"]):
        faults[t] = {}
        for f in range(N_ACTIONS):
            ep = run_episode(pol, cfg, t, f, record=True)
            faults[t][f] = pack(ep)
            faults[t][f]["same"] = ep["intended_at_fault"] == f
    return dict(clean=pack(clean), faults=faults)


def summarise(entries):
    """Across seeds and fault steps: random fault = mean over 5 actions, worst = min over wrong ones."""
    cw, cr, rw, rr, ww, wr = [], [], [], [], [], []
    for e in entries:
        cw.append(e["clean"]["win"]); cr.append(e["clean"]["ret"])
        for t, acts in e["faults"].items():
            eps = list(acts.values())
            rw.append(np.mean([x["win"] for x in eps])); rr.append(np.mean([x["ret"] for x in eps]))
            wrong = [x for x in eps if not x["same"]]
            worst = min(wrong, key=lambda x: x["ret"])
            ww.append(worst["win"]); wr.append(worst["ret"])
    m = lambda v: float(np.mean(v)) if v else None
    return dict(n=len(entries), clean_win=m(cw), clean_ret=m(cr), rand_win=m(rw), rand_ret=m(rr),
                worst_win=m(ww), worst_ret=m(wr), clean_T=[e["clean"]["T"] for e in entries])


def main():
    data, summary = {}, {}
    for obs in OBS:
        for row in ROWS:
            ents = []
            for seed in SEEDS:
                rec = record(obs, row, seed)
                if rec is not None:
                    data[f"{obs}|{row}|{seed}"] = rec
                    ents.append(rec)
            if ents:
                summary[f"{obs}|{row}"] = summarise(ents)
            print(obs, row, "models:", len(ents))
    payload = json.dumps(dict(data=data, summary=summary, actions=ACTION_NAMES,
                              win_max=WIN_MAX_STEPS), separators=(",", ":"))
    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_template.html")).read()
    os.makedirs("figures", exist_ok=True)
    with open("figures/replay.html", "w") as f:
        f.write(html.replace("/*__DATA__*/null", payload))
    print("wrote figures/replay.html", f"({len(payload) / 1e3:.0f} kB of episode data)")


if __name__ == "__main__":
    main()
