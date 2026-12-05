# griprl: decisions log

## Scope: RL learns the grip force; a scripted planner moves the arm (2026-12-05)
- Learning full-arm pick-and-place from scratch with PPO/SAC on a laptop CPU needs millions of steps. MJX/Playground
  scale is in later-B. Locally, RL learns **the decision that matters here: how hard to grip, and when**.
- Base policy: tacsim's scripted planner in `vision_only` mode, i.e. category-average force with open-loop torque.
  The agent outputs a ∈ [-1, 1] at every force-controlled step (close, lift, carry, lower), and the force target is
  `f_cat · 3^a` (×1/3 to ×3). This is **residual RL on the force channel of a base policy**: the P4 Part B framing,
  with the scripted planner standing in for the BC/VLA policy.
- Single-factor ablation: `tactile` changes only the observation (12 pad-force summaries: per pad and channel sums,
  plus their change since the end of closing). Actuation is identical: open-loop torque in both arms.
  Gripper torque (motor current) is part of proprio in both arms, because real servos report it.
- Constant-action sanity check (30 episodes): a=0 reproduces vision_only (22/30 success); ×1/3 force drops or
  times out; ×3 crushes 29/30.
- Reward: sparse terminal (+1 success, −1 crushed or dropped, −0.5 other). The dense variant adds privileged shaping
  (pressing above 0.7 × the true crush force, and slip growth), which is standard sim-only reward shaping.
- Reward-hacking check: the "avoided" rate (not_grasped + timeout) and the mean force factor per category are reported. A
  policy that learns to never grasp fragile items would show up there.
- Held-out evaluation uses instance seeds 70,000+ for the curves and 50,000–50,299 for the final evaluation. The final
  seeds are the same as the gripforce controller comparison, so the tables are directly comparable.

## v1 matrix results (24 runs, 300 held-out instances each, seeds 50,000+; `results/rl_final.csv`, `rl_curves.png`)
| algo | reward | proprio only | + tactile |
|---|---|---|---|
| PPO (300k) | sparse | 20.3% [17.8, 23.1] | 43.3% [40.1, 46.6] |
| PPO (300k) | dense | 27.4% | 34.6% |
| SAC (150k) | sparse | 55.4% [52.2, 58.7] | **66.8%** [63.6, 69.8] |
| SAC (150k) | dense | 50.8% | 65.7% |

- **Touch helps in every cell.** With SAC sparse, egg-carton success goes from 44% to 72%: touch matters most on the fragile tail.
- **But every RL arm is below the a=0 baseline** (= the vision-only planner, 79.3%). Learning made the base policy worse.
- Reward-hacking check (the `avoided` column): 24–52% timeouts or not-grasped for proprio-only, with force factor
  0.34–0.78. **The agent learned to under-grip**, because a timeout cost −0.5 and a crush or drop −1, so
  "don't really grasp" was the cheap exit. Touch reduces it (10–34%) but doesn't remove it.
- Curves: the first evaluation (50k) is already below 79%. Exploration over a ×1/3–×3 force range is destructive early on.
  SAC with touch was still rising at 150k (75% on the curve set).
- The dense privileged shaping didn't help (equal or worse), so it's not worth its privileged-information cost.
- Crash fixes during the run: an instance ending before the first decision crashed reset (now resampled and counted:
  0 in 300 eval resets); a parallel-worker race on tacsim's scene XML (now an atomic write).

## v2 (second and final attempt under the stop rule)
- SAC only, sparse, `avoid_penalty=-1` (avoidance is as bad as failure), `force_range=2`, 300k steps, tactile 0/1 × 3 seeds.
- `scripts/run_matrix_v2.sh` → `runs_v2/`.

## v2 results: the fix worked (same 300 held-out instances, seeds 50,000–50,299)
Scripted baselines were re-run on exactly these instances (`tacsim/results/experts_fragile_s50000.csv`).
The earlier 79.3/82.7/88.7 numbers were on seeds 10,000+, a different draw.

| controller | success [95% Wilson] | crushed | dropped | avoided |
|---|---|---|---|---|
| privileged expert (knows the hidden physics) | 83.7% [79.1, 87.4] | 6.0% | 6.0% | 4.3% |
| **SAC + touch** (3 seeds × 300; seed range 80.0–80.7) | **80.2% [77.5, 82.7]** | 11.7% | 5.1% | 3.0% |
| scripted force loop (tactile_reactive) | 76.3% [71.2, 80.8] | 20.0% | 2.3% | 1.3% |
| vision only (= RL action 0) | 74.7% [69.5, 79.3] | 20.7% | 3.3% | 1.4% |
| SAC proprio only (3 seeds × 300) | 61.8% [58.6, 64.9] | 7.9% | 8.0% | 22.3% |

- **RL with touch, from a sparse terminal reward, beats both hand-designed controllers.** It closes **61%** of the
  vision → privileged gap ((80.2 − 74.7)/(83.7 − 74.7)). It mostly does this by halving crushes (20.7% → 11.7%), at
  the cost of a few more drops.
- **RL without touch is *worse than doing nothing*** (61.8 vs 74.7). With no instance information, the best it can do is
  shade the force per category, and it overfits noise into under-gripping (22% avoided). On this task the bottleneck
  is information, not optimisation, which is the same conclusion as the information-gap figure.
- What changed from v1:
  1. **Reward:** avoidance (timeout or not-grasped) now costs as much as failure. This removed the under-grip
     exploit for the touch agent (avoided 3%).
  2. **Action range** ×2 instead of ×3.
  3. **Longer training:** 300k steps instead of 150k.

  The v1 → v2 change is reported as a reward-design lesson, not hidden.
