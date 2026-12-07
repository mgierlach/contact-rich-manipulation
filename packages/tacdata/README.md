# tacdata: tacsim rollouts as LeRobot v3 datasets

> **In plain words.** Saves every simulated grasp, successes and failures alike, in the standard LeRobot dataset format, so the tools and models used for real-robot data work on it unchanged.

Writes scripted-expert rollouts from `tacsim` as standard LeRobot v3 datasets (parquet + mp4), plus a sidecar
with per-episode labels.

| feature | shape | notes |
|---|---|---|
| `observation.state` | 7 | 6 joint positions + gripper actuator torque |
| `observation.tactile` | 72 | 2 pads × [normal, shear_across, shear_along] × 4 along × 3 across; names like `moving_normal_a3_x1` |
| `observation.grip_force` | 2 | per-pad normal sum (N) |
| `observation.images.front`, `.wrist` | 128×128 video | the wrist camera sits on the gripper housing |
| `action` | 7 | 6 joint targets + **grip-torque fraction** (force as action) |
| `phase` | 2 | [phase index, step within phase]; phases are listed in `tacdata.export.PHASES` |
| `meta/tacsim_episodes.parquet` | per episode | `outcome` (success/crushed/dropped/timeout/...), hidden instance physics (`inst_mass`, `inst_mu`, `inst_crush`, ...), `grip_gain`, expert mode, seed, noise settings |

Each frame pairs the observation the action was computed from with that action (LeRobot convention).
Episodes with failure outcomes are **kept and labelled**, for filtering, weighting or negative examples.

```bash
uv run python scripts/generate.py --root ../../data/tacsim-fragile-expert --n 1000 --mode privileged --split fragile
```
Load with `LeRobotDataset(repo_id, root=..., video_backend="pyav")`. The default torchcodec backend needs a system FFmpeg.

Gotchas, as of LeRobot 0.4.4:
- A shape-`(1,)` int feature fails with NumPy 2, so `phase` is `(2,)`.
- Video encoding uses a spawn process pool, so generation must run from a script with a `__main__` guard.
