# touchvla: Touch In, Force Out for a VLA (SmolVLA)

> **In plain words.** Vision-language-action models (a camera image and an instruction in, robot motion out) usually have no sense of touch. This package adds touch to one (SmolVLA), as an input and as a predicted grip force, and sets up the experiment that shows which of the two helps on fragile items.

Does touch help a vision-language-action policy on fragile items, and is it better used as **input**, as **output**,
or both? Five ablation arms on top of LeRobot's SmolVLA (450M), all switchable from one config:

| arm | tactile input | force output |
|---|---|---|
| V | no | no |
| V+T_in | K tactile tokens in the VLM prefix (or a gated injection into the action expert) | no |
| V+F_out | no | future grip-force chunk as an extra flow-matching channel |
| V+T_in+F_out | yes | yes |
| V+F̂ ("imagined force") | no, at any time | auxiliary force head on the action expert's features |

- `src/touchvla/config.py`: `TouchVLAConfig` (registered as `touchvla`) and the `ARMS` table.
- `src/touchvla/modeling.py`: a `SmolVLAPolicy` subclass. No LeRobot code is copied (see DECISIONS.md for how).
- `src/touchvla/data.py`: tacdata to batches (tactile history, future-force targets, tokenisation), plus live tacsim observations.
- `src/touchvla/evaluate.py`: the closed-loop tacsim harness (force channel to torque, hidden-parameter tails, latency).
- `scripts/train.py`, `scripts/overfit_check.py`, `scripts/eval.py`; `cloud/jobs.py` holds the B-phase job plan (dry run by default).

Local status: tests pass for every arm, the overfit check passes (action MSE 1.28 → 0.20 on training frames), and
it trains on MPS at 2.5 GB. The full 5-arm × 3-seed sweep and the LIBERO reproduction are planned on cloud GPUs,
estimated at ~80 GPU-hours. Details and numbers are in [DECISIONS.md](DECISIONS.md).
