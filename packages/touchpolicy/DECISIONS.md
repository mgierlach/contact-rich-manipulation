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

## Second round: the log-grip fix alone did not help; it was closed-loop execution (2026-12-05, evening)
- Vision ACT, log grip, 20k steps (train loss ~1e-5): 2/100 held-out, and **1/30 on its own training seeds**,
  so not a generalisation problem.
- Teacher-forced check (sim driven by the expert's recorded actions, policy queried at every step with the live
  sim observation vs the dataset frame): identical predictions, joint error 0.02–0.04 rad. No observation
  mismatch; the policy is accurate on the expert's state distribution and fails by compounding drift.
- Execution mode on the same checkpoint, 30 held-out seeds:
  | execution | success | crushed | not grasped |
  |---|---|---|---|
  | 8-step chunks (default, as trained) | 2% (n=100) | 46% | 40% |
  | replan every step, no blending | 0% | 0% | 100% (gripper never settles) |
  | **temporal ensembling 0.01** (ACT paper) | **10%** | 67% | **0%** |
- Ensembling fixes reaching and grasping; what remains is force. ACT's median peak grip is 3.73 N vs 2.9 N for
  every scripted controller on the same seeds; it reaches the crush threshold (peak/crush = 1.0 vs 0.62–0.66).
  Reading: the privileged expert's gripper command is the output of a *force feedback loop* (command drops as pad
  force rises). A vision-only policy imitates the command without seeing the force it reacts to, so it cannot
  reproduce the feedback. This is exactly the A2 hypothesis; vision_touch is the test.
- All ACT evaluations from here use `--ensemble 0.01`.

## A2 result: touch helps grasping, not gentleness (2026-12-06)
100 held-out seeds (50000+), seed-0 models, 20k steps, log grip. Wilson 95% CIs.
| policy | execution | success | crushed | not grasped | median peak grip |
|---|---|---|---|---|---|
| vision | 8-step chunks | 2% [0.6, 7.0] | 46% | 40% | 3.80 N |
| vision_touch | 8-step chunks | 10% [5.5, 17.4] | 57% | 25% | 3.73 N |
| vision | ensemble 0.01 | 13% [7.8, 21.0] | 64% | 4% | 3.76 N |
| vision_touch | ensemble 0.01 | 20% [13.3, 28.9] | 64% | 4% | 3.69 N |
- Ensembled gap 7 pp, not significant (two-proportion z ≈ 1.3). By category (ensembled): crisps 1/37 → 9/37,
  egg cartons 3/32 → 3/32, fruit 9/31 → 8/31.
- Touch does not lower grip force: both crush 64% at the same peak grip, about 0.8 N above the scripted controllers.
  BC copies the expert's force-feedback *command*, not the loop. Without demos of over-squeezing and recovering,
  the touch input has nothing to correct against. Consistent with A3 (touch predicts f_min, R² 0.88, but late use
  doesn't help) and A4 (SAC+touch, which experiences crushes, 80.2%).
- Stop rule applied: two ACT rounds done (gripper precision, then execution). Not pursued: more seeds, DAgger with the
  privileged expert as the corrector (the principled fix for drift and feedback imitation), and a gripper-force
  head trained on residuals. DAgger is the first thing to try with more time.
- A7 ACT arms dropped on this basis (see report/notes/a7.md).
