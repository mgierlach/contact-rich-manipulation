# gripforce: decisions log

## Train the estimators on vision_only data, never on privileged data (2026-12-05)
- In the privileged dataset the commanded and measured grip force were chosen from the hidden instance physics, so
  "touch predicts f_min" there would be leakage. In vision_only data the command depends only on the category
  (plus the hidden gripper gain), so any instance information must come from contact.

## Two touch moments
- `close`: last frame of the close phase. The object is squeezed but still resting on the table, so no weight is felt yet.
- `lift`: the first 10 frames of the lift. The pads now carry the weight. The along-shear *change* since closing removes
  the internal squeeze shear that broke the shear heuristic in tacsim (see tacsim/DECISIONS.md).
- Expectation from the physics: mass is visible at lift (shear ≈ weight); μ only partly (if near slip); crush not at
  all (nothing in the sim reveals it before it happens). So touch can fix the *drop* side of the safe window, not the
  *crush* side.

## Lift-probe controller (A3-C)
- Grasp at the category-level force with the force loop. At lift frame 10, predict log f_min from touch (gradient-boosted trees) and
  re-target to the q=0.75 point of [f̂_min, 0.7 × the category's mean crush force]. Crush stays a category prior.
- Implemented as a `force_hook` on tacsim's ScriptedExpert. It must keep returning its re-targeted value, because the
  expert resets `f_cmd` to the plan's value at every phase start.

## Results (2026-12-05; seeds 50000–50299, same instances as tacsim/griprl baselines)
- Physics inference (5-fold CV R², best model; trained on vision_only data): log mass 0.69 (category) → 0.76 (touch
  at close) → 0.91 (touch during lift); mu 0.02 → 0.55 → 0.72; log f_min 0.61 → 0.71 → 0.88; log crush 0.57 →
  0.59 → 0.58 (not observable, as predicted); grip gain −0.00 → 0.98 → 0.96.
- Online the estimate holds: log f̂ vs log f_min r = 0.89 (14% of episodes never reach lift frame 10 → no f̂).
- Controllers (success / crushed / dropped): privileged 83.7 / 6.0 / 6.0; force loop 76.3 / 20.0 / 2.3;
  lift probe (q=0.75) 75.0 / 22.3 / 1.3; vision only 74.7 / 20.7 / 3.3.
- Force-quantile sweep for the probe: q=0.5 → 72.3 / 21.0 / 5.3; q=0.25 → 57.7 / 19.3 / 21.7.
- **Conclusion: a null result with a mechanism.** Crushes (~20%) do not respond to the post-lift target, so they
  happen during closing at the category-level force, before touch has revealed anything; ~1/5 of crushed instances
  are infeasible (crush < f_min) for every controller. The probe only trades crushes for drops. Touch has to act
  during contact (force loop, RL residual 80.2%), and the crush side needs a different signal (e.g. a compliance
  probe at very low force during closing) — a concrete follow-up, not done.
