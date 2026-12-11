# Porter: VDN with fault injection

| file | what it is |
|---|---|
| `porter_environment.py` | Self-contained `PorterEnv` (numpy only). Copy this one file anywhere. `python porter_environment.py` runs the spec's edge-case tests and prints an ASCII grid. |
| `vdn.py` | VDN training: Q_tot = Q_A + Q_B, one shared MLP (64-64) with agent-id input, double-DQN target, replay buffer, ε-greedy from 1.0 to 0.05 over the first half of training. |
| `evaluate_faults.py` | Frozen greedy evaluation with and without a one-step fault on agent A's action. |
| `visualize.py` | Game animations (GIF) plus training and fault plots. |
| `run_all.sh` | Trains 15k and 30k episodes × 5 seeds × {full, partial} observability in parallel. |
| `results/summary.md` | Tables with all the numbers. |
| `figures/` | Plots and GIFs. |

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install numpy torch matplotlib pillow
./run_all.sh                                   # writes runs/*.pt and runs/*_log.json
.venv/bin/python evaluate_faults.py            # writes results/
.venv/bin/python visualize.py                  # writes figures/
```

## Definitions

* **Win**: the bag is delivered within 8 steps (T ≤ 8). More than 8 steps, or no delivery within the 30-step horizon, is a loss. The best possible time is 5 steps.
* **Return**: undiscounted 10 − T (−30 without delivery). Discounted returns use γ = 0.99.
* **Frozen evaluation**: greedy argmax actions, with no exploration, gradients or updates.
* **Fault injection**: for exactly one step t_f, agent A's chosen action is replaced by a fault action f. Agent B and all other steps are unchanged. The environment and greedy policies are deterministic, so each (t_f, f) pair has exactly one outcome. Every pair is run instead of sampled:
  * *wrong-action fault*: f is each of the 4 actions A did not choose.
  * *random-action fault*: f is drawn uniformly from all 5 actions, as a noisy actuator would be. In 1 of 5 cases it matches A's choice.
  * t_f covers every step of the fault-free episode.

## Results (5 seeds per setting, bag_row = 1)

| obs | training | no-fault win | win after wrong-action fault on A | win after random-action fault on A | mean return, no fault → fault |
|---|---|---|---|---|---|
| full | 15k | 1.00 | 1.00 | 1.00 | 5.00 → 3.40 |
| full | 30k | 1.00 | 1.00 | 1.00 | 5.00 → 3.40 |
| partial | 15k | 0.80 | 0.45 | 0.50 | 3.40 → 0.91 |
| partial | 30k | 1.00 | 0.43 | 0.54 | 4.20 → 0.98 |

* **Full observability.** Every policy delivers in the optimal 5 steps. After any single fault the team still delivers within 8 steps. A BFS over the joint state confirms that each recovery takes the fewest steps possible. The worst case is a fault on the last carry step: A stays while B walks off, so B must come back, grab again and carry. That takes exactly 8 steps, which is still a win. Training for 30k episodes gives the same greedy policy as 15k. Under the 8-step rule, the extra episodes buy no robustness.
* **Partial observability.** This is the harder setting. The bag is visible only one row away, and neither agent can see whether the other holds its handle. Without a fault, the policies are already 0–2 steps from optimal. A fault in A uses up the remaining slack, so about half of the faulted episodes miss the 8-step win, even though all of them still deliver. Later faults hurt more. With 30k episodes the clean win rate rises from 0.80 to 1.00, but robustness to faults does not improve.

Returns for a random and a worst-case fault at each separate time step (bag on row 1) are in `results/fault_by_timestep.md` and `figures/fault_by_timestep.png` (`python fault_by_timestep.py`). Which faults cause losses, and how large those losses are, is in `results/loss_report.md` and `figures/loss_map_*.png`. Plots and animations are in `figures/`. The tables broken down by seed, fault time and fault action are in `results/summary.md`.
