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
