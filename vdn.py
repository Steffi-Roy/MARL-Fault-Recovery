"""
vdn.py -- Value Decomposition Networks (Sunehag et al., 2017) on PorterEnv.

Q_tot(s, a_A, a_B) = Q_A(o_A, a_A) + Q_B(o_B, a_B), trained end-to-end on the
shared team reward with a double-DQN target. Execution is decentralised:
each agent acts greedily on its own Q from its own observation.

Usage:
    python vdn.py --episodes 15000 --seed 0
    python vdn.py --episodes 30000 --seed 0 --obs full
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from porter_environment import PorterEnv, N_ACTIONS

WIN_MAX_STEPS = 8      # the team wins only if it delivers within 8 steps
GAMMA = 0.99


# --------------------------------------------------------------------------
# Network: one shared MLP for both agents, agent id appended to the input
# --------------------------------------------------------------------------
class AgentQNet(nn.Module):
    def __init__(self, obs_dim: int, n_agents: int = 2, hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_agents, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (..., n_agents, obs_dim) -> Q: (..., n_agents, n_actions)"""
        ids = torch.eye(self.n_agents, device=obs.device).expand(*obs.shape[:-1], self.n_agents)
        return self.net(torch.cat([obs, ids], dim=-1))


class VDNPolicy:
    """Frozen decentralised greedy policy used at evaluation time."""

    def __init__(self, qnet: AgentQNet):
        self.qnet = qnet.eval()
        for p in self.qnet.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> list[int]:
        q = self.qnet(torch.as_tensor(obs, dtype=torch.float32))
        return q.argmax(-1).tolist()

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.qnet(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    @staticmethod
    def load(path: str) -> tuple["VDNPolicy", dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        qnet = AgentQNet(cfg["obs_dim"], hidden=cfg["hidden"])
        qnet.load_state_dict(ckpt["state_dict"])
        return VDNPolicy(qnet), cfg


# --------------------------------------------------------------------------
# Replay buffer
# --------------------------------------------------------------------------
class Replay:
    def __init__(self, cap: int, obs_dim: int):
        self.cap, self.n, self.i = cap, 0, 0
        self.o = np.zeros((cap, 2, obs_dim), np.float32)
        self.a = np.zeros((cap, 2), np.int64)
        self.r = np.zeros(cap, np.float32)
        self.o2 = np.zeros((cap, 2, obs_dim), np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, o, a, r, o2, d):
        k = self.i
        self.o[k], self.a[k], self.r[k], self.o2[k], self.d[k] = o, a, r, o2, d
        self.i = (k + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs: int):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(episodes: int, seed: int = 0, obs_mode: str = "full", bag_row: int = 1,
          horizon: int = 30, hidden: int = 64, lr: float = 5e-4, batch: int = 64,
          buffer: int = 50_000, warmup: int = 1_000, target_every: int = 500,
          eps_start: float = 1.0, eps_end: float = 0.05, eps_frac: float = 0.5,
          out_dir: str = "runs", tag: str | None = None, log_every: int = 1000):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)

    env = PorterEnv(obs_mode=obs_mode, horizon=horizon, bag_row=bag_row)
    q = AgentQNet(env.obs_dim, hidden=hidden)
    q_tgt = AgentQNet(env.obs_dim, hidden=hidden)
    q_tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    rb = Replay(buffer, env.obs_dim)

    eps_decay_eps = max(1, int(eps_frac * episodes))
    log = {"return": [], "length": [], "delivered": [], "win": [], "eps": [], "loss": []}
    steps, updates = 0, 0
    t0 = time.time()

    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / eps_decay_eps)
        obs = env.reset()
        ep_ret, ep_loss, n_loss = 0.0, 0.0, 0
        while True:
            if random.random() < eps:
                acts = [random.randrange(N_ACTIONS) for _ in range(2)]
            else:
                with torch.no_grad():
                    acts = q(torch.as_tensor(obs)).argmax(-1).tolist()
            obs2, r, term, trunc = env.step(acts)
            # bootstrap through time-limit truncation unless the obs carries the clock
            done_flag = float(term or (trunc and env.obs_time))
            rb.add(obs, acts, r, obs2, done_flag)
            obs = obs2
            ep_ret += r
            steps += 1

            if rb.n >= warmup:
                o, a, rr, o2, d = rb.sample(batch)
                q_taken = q(o).gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(-1)   # VDN sum
                with torch.no_grad():
                    a2 = q(o2).argmax(-1, keepdim=True)                         # double DQN
                    q_next = q_tgt(o2).gather(-1, a2).squeeze(-1).sum(-1)
                    target = rr + GAMMA * (1.0 - d) * q_next
                loss = F.smooth_l1_loss(q_taken, target)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                updates += 1
                ep_loss += loss.item(); n_loss += 1
                if updates % target_every == 0:
                    q_tgt.load_state_dict(q.state_dict())

            if term or trunc:
                break

        log["return"].append(ep_ret)
        log["length"].append(env.t)
        log["delivered"].append(int(env.delivered))
        log["win"].append(int(env.delivered and env.t <= WIN_MAX_STEPS))
        log["eps"].append(eps)
        log["loss"].append(ep_loss / max(1, n_loss))

        if (ep + 1) % log_every == 0:
            sl = slice(-log_every, None)
            g = greedy_rollout(q, env_kwargs=dict(obs_mode=obs_mode, horizon=horizon, bag_row=bag_row))
            print(f"[{tag or episodes}] ep {ep+1:6d} eps {eps:.3f} "
                  f"train win {np.mean(log['win'][sl]):.3f} ret {np.mean(log['return'][sl]):6.2f} | "
                  f"greedy T={g['length']} win={g['win']} | {time.time()-t0:5.0f}s", flush=True)

    tag = tag or f"vdn_{obs_mode}_{episodes}ep_seed{seed}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(obs_mode=obs_mode, bag_row=bag_row, horizon=horizon, hidden=hidden,
               obs_dim=env.obs_dim, episodes=episodes, seed=seed, lr=lr, batch=batch,
               buffer=buffer, target_every=target_every, eps_end=eps_end,
               eps_frac=eps_frac, gamma=GAMMA, env_steps=steps, updates=updates,
               train_seconds=time.time() - t0)
    torch.save({"state_dict": q.state_dict(), "config": cfg}, os.path.join(out_dir, tag + ".pt"))
    with open(os.path.join(out_dir, tag + "_log.json"), "w") as f:
        json.dump({"config": cfg, "log": log}, f)
    return q, log, cfg


@torch.no_grad()
def greedy_rollout(q: AgentQNet, env_kwargs: dict) -> dict:
    env = PorterEnv(**env_kwargs)
    obs = env.reset()
    ret = 0.0
    while True:
        acts = q(torch.as_tensor(obs)).argmax(-1).tolist()
        obs, r, term, trunc = env.step(acts)
        ret += r
        if term or trunc:
            break
    return {"length": env.t, "return": ret, "delivered": env.delivered,
            "win": int(env.delivered and env.t <= WIN_MAX_STEPS)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=15000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--obs", default="full", choices=["full", "partial"])
    p.add_argument("--bag-row", type=int, default=1)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--out", default="runs")
    args = p.parse_args()
    train(args.episodes, seed=args.seed, obs_mode=args.obs, bag_row=args.bag_row,
          horizon=args.horizon, out_dir=args.out)
