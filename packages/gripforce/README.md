# gripforce: what touch reveals about hidden physics, and when

> **In plain words.** Can a robot learn an object's hidden properties (weight, slipperiness, how hard to hold it) just by feeling it? This package measures what touch reveals and at which moment, which tells you whether a touch-based estimate arrives in time to adjust the grip.

Trained on **vision-only** demonstrations, so nothing leaks from the privileged expert's force choices.

| hidden variable | category only (what vision knows) | + touch at end of close | + touch during lift |
|---|---|---|---|
| gripper gain | −0.00 | **0.98** | 0.96 |
| friction μ | 0.02 | 0.55 | 0.72 |
| log crush threshold | 0.57 | 0.59 | 0.58 |
| log holding force f_min | 0.61 | 0.71 | **0.88** |
| log mass | 0.69 | 0.76 | **0.91** |

(5-fold cross-validated R², best model per cell.)

- Touch recovers what the object needs to be **held** (mass, friction, holding force) and the gripper's own
  calibration, but not when it will **break**: the crush threshold stays at the category prior.
- The lift-probe controller re-targets the grip after lifting with the touch-estimated f_min. It matches vision-only
  (75.0% vs 74.7%): crushes (~20%) happen while closing, before the probe knows anything, and aiming lower only trades
  crushes for drops (q = 0.25: 57.7% success, 21.7% dropped). About a fifth of crushed instances are infeasible for
  every controller (crush threshold below f_min).
- Follow-up, not done: a compliance probe at very low force *during* closing, which is where the crush information is.

![inference](results/infer_physics.png)

```bash
uv run python scripts/infer_physics.py --data ../../data/tacsim-fragile-visiononly --out results/infer_physics
uv run python scripts/train_estimator.py --data ../../data/tacsim-fragile-visiononly --out results/fmin_estimator.pkl
uv run python scripts/eval_controllers.py --estimator results/fmin_estimator.pkl --n 300 --out results/controllers.csv
```
Details: [DECISIONS.md](DECISIONS.md).
