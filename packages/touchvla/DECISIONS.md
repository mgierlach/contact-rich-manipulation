# touchvla: decisions log

## Implementation: subclass, don't fork LeRobot (2026-12-05)
- `TouchVLAPolicy(SmolVLAPolicy)` builds the stock model, then swaps the model's class to `TouchVLAFlowMatching` and
  adds the new modules. Nothing from LeRobot is copied, so upgrades stay cheap.
- **Tactile tokens (`prefix`):** an MLP over an 8-frame tactile history (72 taxels + 2 pad forces) makes K tokens of
  the VLM width. They're appended after the state token with att=1, in the state's causal block, so images and
  language never attend to touch, while the action expert sees it through the VLM KV cache. The VLM stays frozen
  (`train_expert_only`), but gradients still reach the encoder through it.
- **Gated expert fusion (`expert`, ForceVLA-like):** one tactile embedding is added to every action-expert token
  through `tanh(gate)`, with gate = 0 at init. A unit test checks that the arm is *exactly* SmolVLA at init (touch
  doesn't change the output), so any benefit has to be learned.
- **Force output (`flow`):** the future grip-force chunk becomes an 8th action channel and goes through the same flow
  matching. This is a data-only change: SmolVLA pads actions to 32 dims anyway.
- **Imagined force (`aux`, FD-VLA-like):** a regression head reads the action expert's features through a forward hook
  on `action_out_proj`, so it sees exactly what the action head sees. It's trained with an auxiliary MSE
  (weight 0.1) and has no tactile input at any time.
- Force target = **max over the two pads**, the same quantity tacsim's crush model and the expert's force loop use.
  An early draft used the sum; it was corrected before any run.
- Execution of the force channel in tacsim: with touch input, a closed-loop torque correction (the expert's law);
  without touch, an open-loop force→torque map, so the hidden per-episode grip gain shows up as force error.
  This difference is a deliberate part of the ablation.

## Gotchas found on the way
- In lerobot 0.4.4, `SmolVLAPolicy.forward` reads padding from `batch["actions_id_pad"]` (sic), not
  `action_is_pad`. Without that key, out-of-episode actions at episode ends are trained as real targets.
  `data.train_batch` sets both keys.
- `PreTrainedPolicy.from_pretrained` works for the subclass because `__init__` adds the modules before the weights
  load. The overfit check exercises the save → load path.
- Loading `lerobot/smolvla_base` into an arm: `load_state_dict(strict=False)`, then assert that the only missing keys
  belong to the new modules (6 tensors for V+T_in+F_out) and there are no unexpected keys.

## Local results (MPS, M-series laptop; CPU shared with 4 background jobs, so throughput is pessimistic)
- Tests: 8 pass (all 6 arm configs: forward, backward, chunk shapes, gradient reaches each new module; touch changes
  the prefix arm's output; the expert gate starts closed).
- Model: 451M params, **101M trainable** (expert + projections + new modules).
- Overfit test (V+T_in+F_out, 3 episodes, 200 steps, batch 4):
  - Flow loss 0.28 → 0.05.
  - Deterministic reconstruction on training frames:

    | | action MSE | force MSE |
    |---|---|---|
    | pretrained, untuned | 1.28 | 1.34 |
    | fine-tuned | **0.20** | **0.34** |

  - Memory: **2.46 GB on MPS** at batch 4. About 1 s per step (3.5 samples/s) with the CPU saturated.
- Closed-loop harness smoke test: runs end to end. MPS inference ≈ **580 ms per 50-step chunk** (10 flow steps).
  That's above the 33 ms control period, so async chunk execution (rtserve) is mandatory for SmolVLA-class models
  on a laptop. This ties A5 to A6.
- No unsupported MPS ops were hit, so local fine-tuning works. The full sweep still goes to cloud GPUs for throughput.

## Cloud plan (B): `cloud/jobs.py`
- LIBERO reproduction (train on `HuggingFaceVLA/libero`, then evaluate the 4 suites), and the 5-arm × 3-seed sweep (20k steps each, 100
  evaluation episodes each).
- Estimate: ~14 A100-80GB-hours + ~45 A100-40GB-hours + ~21 L4-hours.
- Dry run validates every lerobot CLI flag against the installed `--help`. `--policy.path` is allowlisted because
  lerobot's parser consumes it before help is built (`configs/parser.py:get_path_arg`).

## Log-space gripper channel (2026-12-05)
- Ported the ACT diagnosis (touchpolicy/DECISIONS.md): with mean/std normalisation of the raw grip-torque
  channel, a 2× closing-torque error costs ~0.1 σ — cheap in the loss, a crush or slip on fragile items. `Norm`
  now normalises log(grip) (stats from the dataset, marker key `grip_log`); norm files without the key behave
  as before. Matters for every arm and for the cloud sweeps.

## MPS pilot, arm V, full expert dataset (2026-12-06)
- 300 steps, batch 8, log-grip norm, 527 successful episodes: loss 0.19 → 0.035 (step 300), 1.4 s/step,
  5.6 samples/s, 2.2 GB MPS. 425 s wall time. The training path is verified end to end on the full dataset.
- Closed loop, 10 held-out seeds: 0/10 (8 not grasped, 2 crushed). Expected at 300 steps (~0.15 epochs); it checks
  the plumbing, not the arm. Inference p50 **304 ms per 50-step chunk** on MPS (vs 580 ms in the earlier smoke test
  under CPU contention). Still ~9× the 33 ms control period, so async chunk execution is required (A6).
- Extrapolation for the decision: 20k steps × 3 seeds × 5 arms at 1.4 s/step is ~5.8 days of the laptop, so the
  sweep stays a cloud job (`cloud/jobs.py`). Nothing was run in the cloud (needs approval).
