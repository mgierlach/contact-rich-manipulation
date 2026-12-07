# contact-rich-manipulation: touch in, force out

> **In plain words.** A camera can tell a robot "this is an egg carton", but not how hard it can squeeze this particular one. Here a simulated robot arm gets touch-sensing fingertips, and we test which ways of using touch actually stop it crushing or dropping fragile things. Handling delicate everyday objects is where vision-only grasping breaks down.

Does fingertip touch help a robot handle fragile things it can't judge by eye? A MuJoCo SO-101 arm with simulated
tactile pads picks up egg cartons, crisps bags and fruit whose mass, friction and crush threshold are **hidden**, so
the camera sees only the category. Six packages cover the stack from simulator to dataset, physics probes, RL,
imitation and a VLA.

Short version for reviewers: [ONE_PAGER.md](ONE_PAGER.md).

![vision-only vs privileged expert on the same egg carton](packages/tacsim/results/demo_egg_carton_pair.png)

## Results (same 300 held-out instances for every controller)

![controllers](docs/controllers.png)

| controller | success [95% CI] | crushed |
|---|---|---|
| privileged expert (knows the hidden physics) | 83.7% [79.1, 87.4] | 6.0% |
| **SAC residual on grip force + touch** (3 seeds) | **80.2% [77.5, 82.7]** | 11.7% |
| scripted force loop on the pad sensors | 76.3% [71.2, 80.8] | 20.0% |
| lift probe (touch-estimated holding force) | 75.0% [69.8, 79.6] | 22.3% |
| vision only (category-average force) | 74.7% [69.5, 79.3] | 20.7% |
| SAC residual, proprioception only (3 seeds) | 61.8% [58.6, 64.9] | 7.9% |

1. **Touch closes 61% of the gap to the expert, when the learner can feel the consequences.** RL with touch and a
   sparse reward halves crushes; RL without touch is worse than doing nothing (it has no instance information and
   learns to under-grip). The bottleneck is information, not optimisation.
2. **Touch reveals what the object needs to be held, not when it will break.** A probe on touch during the lift
   predicts the holding force (R² 0.88) and mass (0.91), but the crush threshold stays at the category prior (0.58).
   Using the estimate after lifting doesn't help: crushes are decided while the gripper closes.
3. **Imitation copies the expert's command, not its feedback loop** (a negative result with a mechanism). ACT with
   touch grasps better (not grasped 40% → 25% with chunks) but crushes as often as ACT without it (64% each, same
   median peak grip). It never saw what happens when you squeeze too hard. Two bugs were found on the way: gripper
   precision (fixed with a log-space gripper channel) and compounding drift (fixed with temporal ensembling).
4. **DAgger on the grip channel puts the loop back.** The policy drives, the privileged expert's force loop labels
   the grip it should have commanded, 3 rounds. Success 20% → 36% with touch and 13% → 30% without, crushes 64% →
   47–48%; a control with the same extra training on expert data alone stays at 22%. Touch adds no measurable gain
   on top (36 vs 30%, p = 0.33): once the labels carry the feedback, vision catches up.

![act](docs/act.png)

![dagger](docs/dagger.png)

## Packages
| package | what it is |
|---|---|
| [`tacsim`](packages/tacsim) | the simulator: 2 × 3×4-taxel pads (normal + 2 shear), force-as-action gripper, hidden per-instance physics and gripper gain, scripted experts, Wilson-CI evaluation |
| [`tacdata`](packages/tacdata) | rollouts as standard LeRobot v3 datasets (parquet + mp4), failures kept and labelled |
| [`gripforce`](packages/gripforce) | what touch can reveal about hidden physics, and when; the lift-probe controller |
| [`griprl`](packages/griprl) | residual RL (PPO/SAC) on the grip-force channel, with and without touch |
| [`touchpolicy`](packages/touchpolicy) | ACT with and without touch; DAgger on the grip channel; label-free curation of mixed-quality demos |
| [`touchvla`](packages/touchvla) | touch as input and/or force as output in SmolVLA; laptop pilot done, full sweep is a cloud job |

Every decision, failed attempt and fix is logged in the packages' `DECISIONS.md`.

## Run it
```bash
uv sync --all-packages      # one workspace venv for all packages (plain `uv sync` installs only the root)
uv run pytest -q packages/tacsim
uv run python packages/tacsim/scripts/eval_experts.py --n 300 --split fragile --seed0 50000 --out packages/tacsim/results/experts.csv
uv run python packages/tacdata/scripts/generate.py --root data/tacsim-fragile-expert --n 1000 --mode privileged --split fragile
```
Each package README has its own commands. Everything runs on a laptop (Apple M-series: MuJoCo on CPU, ACT and
SmolVLA on MPS); the RL matrix takes a few hours, ACT training about 1.5 h per policy (20k steps).

## License
MIT (see `LICENSE`). The SO-101 model comes from MuJoCo Menagerie (Apache-2.0).
