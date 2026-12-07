# griprl: residual RL on the grip-force channel, with and without touch

> **In plain words.** A scripted arm does the moving; a small learned agent only decides how hard to squeeze. Comparing the agent with and without touch shows whether feeling the object is what lets it grip gently enough not to crush and firmly enough not to drop.

A scripted planner moves the arm (tacsim's `vision_only` expert); the RL agent decides **how hard to grip, and when**.
At every force-controlled step it outputs a ∈ [−1, 1] and the force target becomes `f_category · 2^a`. The only
difference between the arms is the observation: proprioception (including gripper motor torque, which real servos
report) with or without 12 pad-force summaries. Sparse terminal reward.

| controller (same 300 held-out instances) | success [95% CI] | crushed | dropped | avoided |
|---|---|---|---|---|
| privileged expert | 83.7% [79.1, 87.4] | 6.0% | 6.0% | 4.3% |
| **SAC + touch** (3 seeds × 300) | **80.2% [77.5, 82.7]** | 11.7% | 5.1% | 3.0% |
| vision only (= action 0) | 74.7% [69.5, 79.3] | 20.7% | 3.3% | 1.4% |
| SAC, proprioception only (3 seeds × 300) | 61.8% [58.6, 64.9] | 7.9% | 8.0% | 22.3% |

- Touch closes **61%** of the vision → privileged gap, mostly by halving crushes.
- Without touch, RL is worse than doing nothing: with no instance information it learns to under-grip ("avoided"
  22%). On this task the bottleneck is information, not optimisation.
- The first matrix (v1) let the agent avoid failure by not grasping. The v2 reward makes avoidance cost as much as
  failure. That reward-design lesson is logged in [DECISIONS.md](DECISIONS.md), not hidden.

![curves](results_v2/rl_curves.png)

```bash
uv run python scripts/train.py --algo sac --tactile 1 --reward sparse --seed 0 --steps 300000 --n_envs 4 \
    --force_range 2 --avoid_penalty -1 --out runs_v2/sac_t1_sparse_s0
zsh scripts/run_matrix_v2.sh          # touch 0/1 × 3 seeds, 3 in parallel, a few hours on a laptop CPU
uv run python scripts/analyse.py --runs runs_v2 --out results_v2
```
