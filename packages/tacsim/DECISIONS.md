# tacsim: decisions log

Newest first. Each entry: what changed, why, the evidence. Numbers are from `scripts/eval_experts.py`.

## Expert design frozen (300 shared instances, crush on, hidden gripper gain on)
| mode | success [95% Wilson] | crushed | dropped |
|---|---|---|---|
| privileged | 0.917 [0.880, 0.943] | 0.017 | 0.047 |
| tactile_reactive | 0.927 [0.891, 0.951] | 0.040 | 0.030 |
| vision_only | 0.940 [0.907, 0.962] | 0.037 | 0.007 |

**Finding:** the three scripted modes are statistically indistinguishable. On these object ranges the safe
force band [f_min, 0.7·crush] is wide relative to within-category variation and the ±40% gripper-gain
error. So a well-chosen category-average force, applied open loop, already works. Only `egg_carton`
(narrow band: crush 2–5 N vs f_min up to ~2 N) fails for every mode (≈ 20–30%).
**Consequence for P3 (touch-VLA ablations):** use a narrow-band "fragile" split (egg-like ranges) where
the information really matters, and report the easy categories separately. Don't tune the physics until
touch "wins".

## Crush = force sustained over 50 ms (was 20 ms); crisps contact stiffer (solref 0.015–0.03, was 0.03–0.06)
- All remaining privileged crushes were 1–2-step spikes (6–12 N on a 2 N grasp). Crisps: the bag crept down in
  the hand during carry (very soft MuJoCo contacts also make friction creep), then hit the tray floor while
  held. Eggs: a one-step spike at lift onset.
- Real damage depends on sustained load or energy, not solver spikes. Privileged crisps crushes went from 19% to 3%.

## Hidden per-episode gripper gain U(0.6, 1.4)
- The torque→force map of a hobby servo (Feetech STS3215) is poorly calibrated and drifts with temperature
  and wear. This is the most realistic reason an open-loop force command is wrong, and touch fixes it by
  closing the loop.
- `vision_only` commands open loop. `privileged` and `tactile_reactive` track the measured pad force: a
  multiplicative torque correction (±10%/step) plus a gentle ramp from 40% to 100% of target over 20 steps from first
  contact. Without the ramp, the first-contact transient at gain 1.4 crushed fragile items before
  feedback acted.

## Dropped: load-based grip adaptation from pad shear (tactile_reactive v2)
- The idea: needed normal force = pad shear ÷ (μ_lo/1.5), as in human grip-force adaptation.
- It failed because shear isn't zero before lift. The moving jaw's arc and curved contacts produce internal
  shear (box: −1.9 / +1.2 N per pad before any load), so the force ratcheted to the cap. Crisps crushed 52%;
  fruit 100% timeouts.
- Doing it properly needs per-pad baseline subtraction and a vertical-axis projection. Left for the learned
  policies. Two failures, so I simplified (stop rule).

## Dropped: shear-ratio and near-crush heuristic (tactile_reactive v1)
- "Back off at 0.6× mean crush" cut force below what heavy, low-μ eggs needed (31% timeouts).

## Dropped: inferring crush force from contact softness
- Jaw squeeze per newton barely changes across each category's solref range (crisps 5.2 vs 2.7 mrad,
  inverted; rigid items about 0). MuJoCo's solref mainly changes contact dynamics, not static stiffness.
  So I kept softness and crush independent.

## Bottle = table-only cylinder + finger-only capsule
- Cylinder-vs-sphere-taxel contact uses general convex collision and blew up under grip force (≈25% of
  bottle episodes, NaN QACC). Two tuning attempts (condim, carry speed, force level) didn't help.
- Fix: a capsule of the same radius (analytic capsule–sphere contact), inset 3 mm from the ends, collides
  with the taxels. The visible cylinder collides only with the table, through the table's **own collision
  bit (4)**.
- **Correction:** the first version used bit 1, which the arm meshes also use. The moving jaw then hit
  the cylinder, so the bottle was squeezed by one pad only. That produced a "2× torque→force error on
  curved objects", which I briefly took for real physics. It was the bitmask bug.

## No silent resets; explicit outcome label
- MuJoCo's auto-reset on instability teleported the object to its parking pose mid-episode, which looked
  like a failure for no reason. Autoreset is now disabled. Non-finite qacc or |qvel| > 1e3 ends the episode
  as `sim_error`.
- Every episode gets exactly one `outcome`, in priority order: sim_error > crushed > dropped > success >
  timeout / not_grasped. This is also the failure label used in the datasets.

## Grasp mechanics
- **Opening sized per object** (`open_angle(width + 3 cm)`), not full open. Fully open, the jaw had far to
  travel at low torque, so contact happened at speed and crushed eggs on impact.
- **Close until grasped:** both pads loaded and the jaw stopped for 8 steps, with a 150-step bound.
- **Hand centring:** if only the moving pad touches, shift the hand toward it (0.4 mm/step, at most 6 mm).
  A light object stuck on the table by friction otherwise stalls a low-torque jaw with one-sided contact.
- **Settle phase** (30 steps) at the end, so a rolling object can come to rest.
- **condim** 4 for objects (condim-6 rolling friction made cylinders on their rim unstable), but 6 for
  spheres (without rolling friction a sphere never stops).
- **Force target** = log-interpolation at q=0.75 inside [f_min, 0.7·crush]. At q=0.5 (the geometric mean),
  about 30% of light bags slipped, because f_min only covers gravity with a 1.5× margin, not carrying loads.
- **Gripper servo:** armature 0.002 (the default 0.028 made contact impacts dominate) and kp 50.
  Euler integrator: implicitfast was not more stable and gave lower success in a 6-way sweep.

## Earlier (before this log): touch sensor and gripper basics
- touch_grid look direction and fov semantics come from the plugin source (looks along −z, fov is a
  half-angle). There are 12 sphere taxels per pad (box-on-box contact gave only corner points).
- Objects have contact priority 3, so object friction is used rather than the pair maximum.
- The moving pad is pre-tilted −0.40 rad, so the pads are parallel at a 37 mm opening (SO-101 single moving jaw).
- The gripper target is slew-rate limited, snaps on wind-up, and gets a free-motion torque until contact,
  then the commanded limit, latched until the gripper is commanded open.
