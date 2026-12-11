"""
porter_environment.py -- self-contained Porter environment (PorterEnv).

Two agents, A (left lane) and B (right lane), must carry a bag to the goal
row (row 0). The bag only moves when both agents hold their handles and
choose the same move (UP or DOWN) in the same step ("joint carry").

Portable: depends only on numpy (and the standard library). Copy this single
file into any project.

    from porter_environment import PorterEnv
    env = PorterEnv(obs_mode="full", horizon=30, bag_row=1)
    obs = env.reset()                          # (2, obs_dim)
    obs, reward, terminated, truncated = env.step([a_A, a_B])
    print(env.render())                        # ASCII picture of the grid

Rules follow the specification exactly (v2 "walk-off" movement rule by
default; the archived v1 "blocked push" rule is available via variant="v1").
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
N_ROWS = 5            # rows 0..4, row 0 = goal row, row 4 = start row
N_AGENTS = 2          # A (lane 0) and B (lane 1)
N_ACTIONS = 5

STAY, UP, DOWN, GRAB, DROP = range(N_ACTIONS)
ACTION_NAMES = ["STAY", "UP", "DOWN", "GRAB", "DROP"]
DELTA = {UP: -1, DOWN: +1}

STEP_REWARD = -1.0
DELIVERY_BONUS = 10.0


class PorterEnv:
    """Deterministic two-agent cooperative bag-carrying gridworld.

    Parameters
    ----------
    obs_mode : "full" | "partial"
    horizon  : time limit in steps (default 30)
    bag_row  : initial bag row, 1..4 (default 1)
    variant  : "v2" (default, walk-off: a holder that moves alone lets go)
               "v1" (archived blocked push: a holder that moves alone is held
               in place and keeps its handle)
    """

    n_agents = N_AGENTS
    n_actions = N_ACTIONS
    n_rows = N_ROWS
    action_names = ACTION_NAMES

    def __init__(self, obs_mode: str = "full", horizon: int = 30,
                 bag_row: int = 1, variant: str = "v2"):
        if obs_mode not in ("full", "partial"):
            raise ValueError("obs_mode must be 'full' or 'partial'")
        if not 1 <= bag_row <= N_ROWS - 1:
            raise ValueError("bag_row must be in 1..4")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if variant not in ("v1", "v2"):
            raise ValueError("variant must be 'v1' or 'v2'")

        self.obs_mode = obs_mode
        self.horizon = int(horizon)
        self.init_bag_row = int(bag_row)
        self.variant = variant

        if obs_mode == "full":
            self.obs_dim = N_ROWS + 1 + N_ROWS + 1 + N_ROWS          # 17
            self.partner_features = list(range(6, 12))
            self.obs_time = False
        else:
            self.obs_dim = N_ROWS + 1 + self.horizon + 3 + 1          # 40 for H=30
            self.partner_features = [N_ROWS + 1 + self.horizon + 3]   # 39 for H=30
            self.obs_time = True

        self.reset()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.rows = [N_ROWS - 1, N_ROWS - 1]   # both agents start on row 4
        self.grips = [False, False]
        self.bag = self.init_bag_row
        self.t = 0
        self.done = False
        self.delivered = False
        return self.observations()

    def state(self) -> tuple:
        """(row_A, row_B, bag_row, grip_A, grip_B)"""
        return (self.rows[0], self.rows[1], self.bag,
                int(self.grips[0]), int(self.grips[1]))

    def set_state(self, state: tuple, t: int = 0) -> np.ndarray:
        """Place the env in an arbitrary joint state (useful for analysis)."""
        rA, rB, bag, gA, gB = state
        self.rows = [int(rA), int(rB)]
        self.bag = int(bag)
        self.grips = [bool(gA), bool(gB)]
        self.t = int(t)
        self.delivered = self.bag == 0
        self.done = self.delivered or self.t >= self.horizon
        return self.observations()

    def step(self, actions):
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        a = [int(actions[0]), int(actions[1])]
        for ai in a:
            if not 0 <= ai < N_ACTIONS:
                raise ValueError(f"invalid action {ai}")

        # grips *before* the step decide whether this is a joint carry
        joint_carry = (self.grips[0] and self.grips[1]
                       and a[0] == a[1] and a[0] in (UP, DOWN))

        if joint_carry:
            new_bag = self.bag + DELTA[a[0]]
            if 0 <= new_bag <= N_ROWS - 1:       # against the wall nothing moves
                self.bag = new_bag
                self.rows = [new_bag, new_bag]   # both keep holding
        else:                                    # each agent on its own
            for i in range(N_AGENTS):
                ai = a[i]
                if ai in (UP, DOWN):
                    nr = self.rows[i] + DELTA[ai]
                    if 0 <= nr <= N_ROWS - 1:
                        if self.variant == "v1" and self.grips[i]:
                            pass                 # v1: held in place, keeps handle
                        else:
                            self.rows[i] = nr
                            self.grips[i] = False  # walk-off rule
                elif ai == GRAB and self.rows[i] == self.bag:
                    self.grips[i] = True
                elif ai == DROP:
                    self.grips[i] = False

        self.t += 1
        self.delivered = self.bag == 0
        terminated = self.delivered
        truncated = (not self.delivered) and self.t >= self.horizon
        self.done = terminated or truncated
        reward = STEP_REWARD + (DELIVERY_BONUS if terminated else 0.0)
        return self.observations(), reward, terminated, truncated

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def observations(self) -> np.ndarray:
        obs = np.zeros((N_AGENTS, self.obs_dim), dtype=np.float32)
        for i in range(N_AGENTS):
            j = 1 - i
            o = obs[i]
            o[self.rows[i]] = 1.0
            o[5] = float(self.grips[i])
            if self.obs_mode == "full":
                o[6 + self.rows[j]] = 1.0
                o[11] = float(self.grips[j])
                o[12 + self.bag] = 1.0
            else:
                o[6 + min(self.t, self.horizon - 1)] = 1.0
                base = 6 + self.horizon
                d = self.bag - self.rows[i]
                if d == -1:
                    o[base + 0] = 1.0   # bag one row above (toward goal)
                elif d == 0:
                    o[base + 1] = 1.0   # bag on agent's row
                elif d == 1:
                    o[base + 2] = 1.0   # bag one row below
                same_row = self.rows[i] == self.rows[j]
                o[base + 3] = float(same_row and self.rows[i] != self.bag)
        return obs

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render(self) -> str:
        """ASCII picture. Uppercase letter = holding its handle."""
        lines = [f"t={self.t:2d}  state={self.state()}"]
        for r in range(N_ROWS):
            cells = []
            for lane in range(N_AGENTS):
                name = "AB"[lane]
                here = self.rows[lane] == r
                bag = self.bag == r
                if here:
                    s = f"[{name}]" if self.grips[lane] else f" {name.lower()} "
                    s = s if not bag or self.grips[lane] else f"={name.lower()}="
                elif bag:
                    s = "==="
                else:
                    s = " . "
                cells.append(s)
            tag = "  <- goal" if r == 0 else ("  <- start" if r == N_ROWS - 1 else "")
            lines.append(f"row {r} |{cells[0]}|{cells[1]}|{tag}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Self-test of the spec's edge cases
# --------------------------------------------------------------------------
def _self_test():
    def mk(state, **kw):
        e = PorterEnv(**kw)
        e.set_state(state)
        return e

    # shortest delivery, bag row 1 and 2
    for bag_row, seq in [(1, [UP, UP, UP, GRAB, UP]), (2, [UP, UP, GRAB, UP, UP]),
                         (3, [UP, GRAB, UP, UP, UP]), (4, [GRAB, UP, UP, UP, UP])]:
        e = PorterEnv(bag_row=bag_row)
        ret = 0.0
        for k, a in enumerate(seq):
            _, r, term, trunc = e.step([a, a])
            ret += r
        assert term and e.t == 5 and ret == 5.0, (bag_row, e.state(), ret)

    # wall: UP on row 0 does nothing
    e = mk((0, 0, 2, 0, 0)); e.step([UP, UP]); assert e.state() == (0, 0, 2, 0, 0)
    # joint carry into wall: bag on row 4, both DOWN
    e = mk((4, 4, 4, 1, 1)); e.step([DOWN, DOWN]); assert e.state() == (4, 4, 4, 1, 1)
    # one holder, both UP -> not a carry
    e = mk((2, 2, 2, 1, 0)); e.step([UP, UP]); assert e.state() == (1, 1, 2, 0, 0)
    # both hold, one stays, other moves
    e = mk((2, 2, 2, 1, 1)); e.step([STAY, UP]); assert e.state() == (2, 1, 2, 1, 0)
    # both hold, one drops, other moves
    e = mk((2, 2, 2, 1, 1)); e.step([DROP, DOWN]); assert e.state() == (2, 3, 2, 0, 0)
    # grab off the bag row
    e = mk((3, 3, 2, 0, 0)); e.step([GRAB, GRAB]); assert e.state() == (3, 3, 2, 0, 0)
    # holder moving into wall keeps handle
    e = mk((4, 4, 4, 1, 0)); e.step([DOWN, STAY]); assert e.state() == (4, 4, 4, 1, 0)
    # walk past the bag
    e = mk((3, 3, 2, 0, 0)); e.step([UP, UP]); e.step([UP, UP]); assert e.state()[:2] == (1, 1)
    # v1 blocked push
    e = mk((2, 2, 2, 1, 0), variant="v1"); e.step([UP, UP]); assert e.state() == (2, 1, 2, 1, 0)
    # truncation
    e = PorterEnv(horizon=3)
    for _ in range(3):
        _, r, term, trunc = e.step([STAY, STAY])
    assert trunc and not term
    # obs dims
    assert PorterEnv("full").obs_dim == 17 and PorterEnv("partial").obs_dim == 40
    assert PorterEnv("partial").partner_features == [39]
    print("porter_environment self-test passed")


if __name__ == "__main__":
    _self_test()
    env = PorterEnv()
    print(env.render())
