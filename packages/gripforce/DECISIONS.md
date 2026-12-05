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
