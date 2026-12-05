# tacsim: a tactile SO-101 pick-and-place simulator with hidden object physics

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

## Results so far (300 shared instances per mode)
| mode | success [95% CI] | crushed | dropped |
|---|---|---|---|
| privileged | 0.917 [0.880, 0.943] | 0.017 | 0.047 |
| tactile_reactive | 0.927 [0.891, 0.951] | 0.040 | 0.030 |
| vision_only | 0.940 [0.907, 0.962] | 0.037 | 0.007 |

So far, **scripted** touch doesn't beat a well-chosen category-average force on these ranges. The safe
force band is wide, except for egg cartons (≈ 70–80% success for every mode). That's a result in itself,
and it sets the design of the learning experiments: they need a narrow-band fragile split. Everything
that went wrong getting here, and how it was fixed, is in [DECISIONS.md](DECISIONS.md).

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
