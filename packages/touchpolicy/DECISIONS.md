# touchpolicy: decisions log

## ACT ablation: same data, same architecture, only inputs differ (2026-12-05)
- `vision`: front and wrist images (128 px) + 7-D joint state. `vision_touch`: plus
  `observation.environment_state` = [72 taxels, 2 pad forces] through ACT's dedicated env-state token. LeRobot types
  `observation.tactile` as STATE, but ACT only reads `observation.state` and `observation.environment_state`.
- ACT's default normalisation map has no ENV entry, so the touch input would go in unnormalised. ENV is added
  explicitly (MEAN_STD), with stats concatenated from the tactile and grip_force dataset stats.
- Smaller than default ACT for MPS: dim 256, 4 encoder layers and 1 decoder layer, chunk 30. **n_action_steps = 8** (re-plan
  about every 0.27 s), because touch can only help if the policy re-plans while in contact; executing a 1 s chunk open loop
  would blunt it.
- Training data: **successful** privileged-expert episodes (standard BC). The policy has to infer the hidden instance
  from what it senses in order to imitate the expert's instance-specific force.
- Eval: closed loop in tacsim on held-out seeds 50,000+, using the same outcome labels and Wilson CIs as everything else.
- Custom training loop (~100 lines) instead of `lerobot-train`, for explicit feature selection and the success-only
  episode filter.

## ACT failure diagnosed: gripper precision, not data (2026-12-05)
- First ACT models (8k steps, batch 32, raw gripper channel): vision 4/100, vision_touch 3/100 on seeds 50000+
  (vision: crushed 53, not_grasped 30; vision_touch: not_grasped 56, crushed 39). Privileged expert: 83.7%.
- Ruled out, in order:
  1. Data/env mismatch: replaying recorded actions from the seed reproduces outcome and state exactly (drift 0.0);
     images match up to codec error (mean |Δ| 0.015); tactile and grip_force inputs identical to the export.
  2. Arm control: open-loop joint error on training episodes is small (0.01–0.08 rad; release is the worst).
     Closed-loop on training seed 0 the policy succeeds.
- Cause: grip-command precision. Training seed 1: expert holds at 0.027–0.059 torque fraction, the policy
  commands 0.06–0.07 and crushes at 1.96 N. With mean/std normalisation the channel's scale is set by the
  open/closed jump (1.0 vs ~0.05), so a 2× torque error costs ~0.1 σ in the L1 loss. Fragile items need a 2×
  error to be impossible. The hidden per-robot grip gain makes this worse for vision-only.
- Fix: train the gripper channel in log space (`grip_to_log` / `grip_from_log`, stats patched; `--grip_raw`
  restores the old behaviour) and train longer (20k steps). Old models kept as `runs/act_*_s0_gripraw8k`.
