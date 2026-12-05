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
