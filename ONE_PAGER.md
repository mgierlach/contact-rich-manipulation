# contact-rich-manipulation in one page

**Problem.** A camera sees "egg carton", not how heavy, slippery or fragile this particular one is. Can fingertip
touch fill that gap, and which way of using it works: a hand-written force loop, a physics estimate, RL, or imitation?

**What I built.** A MuJoCo SO-101 simulator with two 3×4-taxel tactile pads and a force-as-action gripper. Every
object instance has hidden mass, friction and crush threshold, and every episode a hidden gripper calibration
error. Rollouts are written as standard LeRobot datasets. On top: physics probes, residual RL on grip force, ACT
with and without touch, label-free demo curation, and a touch-conditioned SmolVLA (laptop pilot).

**Results (same 300 held-out instances).**
| controller | success |
|---|---|
| expert that knows the hidden physics | 83.7% |
| **RL with touch** | **80.2%** |
| scripted force loop on touch | 76.3% |
| vision only | 74.7% |
| RL without touch | 61.8% |

![controllers](docs/controllers.png)

- Touch reveals what an object needs to be held (R² 0.88 for holding force), not when it will break.
- ACT with touch grasps better but crushes as often as ACT without it (64%): behaviour cloning copies the expert's
  grip command, not the feedback loop that produced it. DAgger on the grip channel, with the privileged expert's
  force loop as the corrector, fixes much of it: success 20% → 36% (13% → 30% without touch), crushes 64% → 47%.
- Label-free curation (actions and pad forces only) finds 94% of failed demos at 87% precision.

**What it means.** On this task touch pays off when the learner can experience the consequence of force (RL, closed
loops), not from imitation alone; DAgger-style correction supplies that experience to an imitation policy.

**Next.** More DAgger rounds and seeds; the full SmolVLA comparison on cloud GPUs; a real arm
with fingertip force sensors.
