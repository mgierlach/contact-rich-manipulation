# tacsim: a tactile SO-101 pick-and-place simulator with hidden object physics

> **In plain words.** A simulated robot arm with touch-sensing fingertips that picks up fragile objects whose weight and breaking point it can't see. It is the test bench for everything else in this repo: cheap to run, repeatable, and with the true value of every hidden property known.

A MuJoCo simulation of the SO-101 arm (MuJoCo Menagerie model, Apache-2.0) with two **3×4 taxel
fingertip pads** (MuJoCo `touch_grid`: normal + 2 shear channels per taxel, like a 12-point tactile pad). It
includes a force-limited gripper and fragile retail objects whose mass, friction, softness and
crush force vary per instance and are **hidden from vision**.

Part of `contact-rich-manipulation` (touch-in / force-out). The datasets and policies built on it are in
the sibling packages.

## What is in it
| | |
|---|---|
| `TacSimEnv` | Gymnasium env, 30 Hz control, 600 Hz physics. Action = 5 arm joint targets + gripper target + **grip-torque fraction** (force-as-action). Obs = joint state, `tactile` (2×3×4×3), optional cameras. |
| objects | crisps bag, egg carton, bottle, fruit, box. Category is visible; instance physics is hidden. |
| hidden gripper gain | per episode, U(0.6, 1.4) on the torque→force map (servo calibration error) |
| events | `crushed` (pad force sustained over 50 ms above the instance's crush force), `dropped`, `success` (resting in the tray, released), `sim_error` |
| `ScriptedExpert` | `privileged` (true physics + force loop), `tactile_reactive` (category average + force loop on touch), `vision_only` (category average, open loop) |
| `evaluate` | outcome tables with Wilson 95% intervals |

## Results (fragile split, the same 300 held-out instances per controller, seeds 50,000–50,299)
| mode | success [95% CI] | crushed | dropped |
|---|---|---|---|
| privileged (true physics + force loop) | 83.7% [79.1, 87.4] | 6.0% | 6.0% |
| tactile_reactive (category force + loop on touch) | 76.3% [71.2, 80.8] | 20.0% | 2.3% |
| vision_only (category force, open loop) | 74.7% [69.5, 79.3] | 20.7% | 3.3% |

The fragile split narrows the safe force band (egg cartons, crisps bags, fruit, with crush thresholds close to the
holding force). On the first, standard split all three modes scored 92–94%: the band was wide enough that a
category-average force was fine, so the learning experiments use the fragile split. `info_gap_fragile.png` shows
the share of instances whose safe window excludes the category-average force. Everything that went wrong getting
here, and how it was fixed, is in [DECISIONS.md](DECISIONS.md).

![info gap](results/info_gap_fragile.png)

## Use
```bash
uv run pytest -q
uv run python scripts/eval_experts.py --n 300 --out results/experts.csv
```
```python
from tacsim.env import TacSimEnv
from tacsim.expert import ScriptedExpert
env = TacSimEnv(cameras=("front",))
obs, info = env.reset(seed=0, options={"category": "egg_carton"})
frames, info = ScriptedExpert(env, "tactile_reactive").rollout()
print(info["outcome"], info["peak_grip"], info["instance"])
```

## Honest limits
- Contact softness is MuJoCo's solref, not FEM, and "crush" is a force threshold, not deformation.
- The taxels are rigid spheres on a rigid pad. The real soft-yubi pad is soft and magnetic.
- The grasps are top-down only, with one object per scene, and there is no sim-to-real validation yet.
