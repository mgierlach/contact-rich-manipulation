"""Scripted pick-and-place experts.

* privileged: knows the instance's hidden physics and aims high inside the safe band [f_min, 0.7*crush]
  (log scale, FORCE_Q); closes the force loop on the measured pad force. Upper bound.
* vision_only: force target from CATEGORY-average physics (what appearance tells you), commanded open
  loop through the nominal torque->force calibration. Exposed to instance variation AND to the hidden
  per-episode gripper gain (servo calibration error).
* tactile_reactive: same category-average target, but closes the force loop on the measured pad force,
  so the gripper-gain error cancels. (Load-based adaptation from pad shear was tried and dropped; see
  DECISIONS.md.)

All experts output the env's 7-D action: 6 joint targets + grip-torque fraction.
"""
from __future__ import annotations

import numpy as np

from .env import TAU_MAX, TacSimEnv
from .objects import CATEGORIES, category_mean

# Heights refer to the 'grasp_face' site (centre of the fixed pad's contact surface), which sits 16 mm above
# the fingertips. The fixed pad is placed flush beside the object; the moving jaw presses the object onto it.
Z_HOVER, Z_CARRY = 0.075, 0.075
PAD_ABOVE_TIP = 0.016
CENTER_STEP, CENTER_MAX = 0.0004, 0.006   # m per step, max total hand-centring shift
GAP = 0.001                    # clearance between fixed pad and object side before closing
OPEN, CLOSED = 1.2, -0.17
RAMP_STEPS = 20
TRACK_GAIN = 0.3                # per-step exponent of the multiplicative torque correction
FORCE_Q = 0.75                 # where in the safe force band to aim (0 = f_min, 1 = 0.7*crush)
SPEED = 0.12                   # m/s Cartesian


def open_angle(width_m: float, clearance_m: float = 0.03) -> float:
    """Jaw angle giving a taxel-tip gap of width + clearance (gap ~= 9.6 mm + 67 mm/rad * angle, measured)."""
    return float(np.clip((width_m + clearance_m - 0.0096) / 0.067, 0.3, 1.4))


def torque_for_force(force_n: float, k_n_per_nm: float) -> float:
    return float(np.clip(force_n / k_n_per_nm / TAU_MAX, 0.02, 1.0))


class ScriptedExpert:
    def __init__(self, env: TacSimEnv, mode: str = "privileged", k_n_per_nm: float = 16.0,
                 rng: np.random.Generator | None = None, noise: float = 0.0, force_hook=None):
        self.env, self.mode, self.k, self.noise = env, mode, k_n_per_nm, noise
        # optional learned re-targeting: force_hook(phase, step_in_phase, obs, f_cmd) -> f_cmd
        self.force_hook = force_hook
        self.rng = rng or np.random.default_rng(0)

    # ------------------------------------------------------------------ planning
    def target_force(self) -> float:
        inst = self.env.inst if self.mode == "privileged" else category_mean(self.env.inst.category, self.env.split)
        # aim high inside the safe band [f_min, 0.7*crush] (log scale): f_min only covers gravity with a 1.5x margin,
        # not the inertial loads of carrying; q=0.5 dropped ~30% of light bags, q=0.75 ~3% (DECISIONS.md)
        lo, hi = inst.f_min(), 0.7 * inst.crush
        return float(np.exp(np.log(lo) + FORCE_Q * (np.log(hi) - np.log(lo)))) if hi > lo else float(hi)

    def _grasp_yaw(self) -> float:
        e = self.env
        q = e.d.xquat[e.obj]
        obj_yaw = 2 * np.arctan2(q[3], q[0])
        c = CATEGORIES[e.inst.category]
        if c.geom == "box" and c.size[1] < c.size[0]:
            obj_yaw += np.pi / 2
        # closing axis along the object's x (narrow side for boxes); pick the equivalent yaw nearest 0
        return float((obj_yaw + np.pi / 2) % np.pi - np.pi / 2)

    def plan(self) -> list[tuple]:
        """List of (name, xyz, yaw, gripper_target, force_or_None, n_steps_min)."""
        e = self.env
        p = e.d.xpos[e.obj].copy()
        h = e.half_height()
        z_grasp = max(PAD_ABOVE_TIP + 0.004, h)
        yaw = self._grasp_yaw()
        c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        self._closing_dir = c                    # fixed pad -> object; the moving jaw closes along -c
        face = p - c * (self._half_width() + GAP)
        tx, ty = e_tray()
        tray_face = np.array([tx, ty, 0.0]) - np.array([1.0, 0, 0]) * (self._half_width() + GAP)
        back = np.array([-0.006, 0.0, 0.0])   # at the tray the closing axis is +x; back the fixed pad off on release
        f = self.target_force()
        op = open_angle(2 * self._half_width())
        return [
            ("hover", np.array([face[0], face[1], Z_HOVER]), yaw, op, None, 0),
            ("descend", np.array([face[0], face[1], z_grasp]), yaw, op, None, 0),
            ("close", np.array([face[0], face[1], z_grasp]), yaw, CLOSED, f, 50),
            ("lift", np.array([face[0], face[1], Z_CARRY]), yaw, CLOSED, f, 0),
            ("carry", np.array([tray_face[0], tray_face[1], Z_CARRY]), 0.0, CLOSED, f, 0),
            ("lower", np.array([tray_face[0], tray_face[1], z_grasp + 0.012]), 0.0, CLOSED, f, 25),
            ("release", np.array([tray_face[0], tray_face[1], z_grasp + 0.012]) + back, 0.0, OPEN, None, 15),
            ("retreat", np.array([tray_face[0], tray_face[1], Z_HOVER]) + back, 0.0, OPEN, None, 0),
            ("settle", np.array([tray_face[0], tray_face[1], Z_HOVER]) + back, 0.0, OPEN, None, 30),
        ]

    def _half_width(self) -> float:
        c = CATEGORIES[self.env.inst.category]
        return min(c.size[0], c.size[1]) if c.geom == "box" else c.size[0]

    # ------------------------------------------------------------------ rollout
    def rollout(self, record: bool = True, max_steps: int | None = None):
        """Run one episode from the current env state. Returns (frames, final_info).
        Each frame is (observation the action was computed from, action, info after the step)."""
        g = self.rollout_gen(record, max_steps)
        try:
            next(g)
            while True:
                g.send(None)
        except StopIteration as stop:
            return stop.value

    def rollout_gen(self, record: bool = True, max_steps: int | None = None):
        """Generator version of `rollout`. At every force-controlled step it yields (phase, step, obs, f_cmd)
        and accepts an optional override of the force target via send(); used by RL wrappers."""
        e = self.env
        frames = []
        obs = e._obs()
        q = e.d.qpos[e.arm_qadr[:5]].copy()
        site = e.d.site_xpos[e.m.site("grasp_face").id].copy()
        cur_yaw = None
        info = e._info()
        self.force_trace = []
        f_cmd = None
        center = np.zeros(3)                       # hand-centring shift accumulated during "close"
        self._tau_scale = 1.0
        self._contact_k = None
        for name, xyz, yaw, grip, force, n_min in self.plan():
            self.phase = name
            if name in ("close", "lift"):
                xyz = xyz + center
            dist = np.linalg.norm(xyz - site)
            n = max(n_min, int(np.ceil(dist / SPEED * 30)) + 3)
            start, yaw0 = site.copy(), (yaw if cur_yaw is None else cur_yaw)
            if force is not None:
                f_cmd = force

            if name == "close":
                n = 150                      # upper bound; ends early once grasped and settled
                settled = 0
            for k in range(n):
                if name == "close":
                    f_pads = e.pad_normal_sums()
                    jaw_v = abs(float(e.d.qvel[e.m.jnt_dofadr[e.m.joint("gripper").id]]))
                    settled = settled + 1 if (f_pads.min() > 0.05 and jaw_v < 0.02) else 0
                    if settled >= 8 and k >= n_min // 3:
                        break
                    # hand centring: moving pad touches but the fixed pad does not -> the object is stuck on
                    # the table short of the fixed pad; move the hand toward it (like a compliant wrist would)
                    if f_pads[1] > 0.05 and f_pads[0] < 0.05 and np.linalg.norm(center) < CENTER_MAX:
                        center = center + self._closing_dir * CENTER_STEP
                        xyz = xyz + self._closing_dir * CENTER_STEP
                        start = start + self._closing_dir * CENTER_STEP
                s = min(1.0, (k + 1) / max(1, n - 3))
                s = 0.5 - 0.5 * np.cos(np.pi * s)
                pos = start + s * (xyz - start)
                y = yaw0 + s * (yaw - yaw0)
                q, _ = e.ik_face.solve(pos, y, q, iters=30)
                if self.noise:
                    q = q + self.noise * self.rng.standard_normal(5)
                if force is not None:
                    if self.force_hook is not None:
                        f_cmd = self.force_hook(name, k, obs, f_cmd)
                    override = yield (name, k, obs, f_cmd)
                    if override is not None:
                        f_cmd = float(override)
                f_use = f_cmd
                if force is not None and self.mode != "vision_only":
                    # gentle grasp: from first contact, ramp the force target 40% -> 100% over RAMP_STEPS
                    if self._contact_k is None and float(obs["tactile"][:, 0].sum(axis=(1, 2)).max()) > 0.1:
                        self._contact_k = 0
                    if self._contact_k is not None:
                        self._contact_k += 1
                        f_use = f_cmd * min(1.0, 0.4 + 0.6 * self._contact_k / RAMP_STEPS)
                    else:
                        f_use = 0.4 * f_cmd
                    # closed-loop force tracking from touch: corrects the open-loop torque->force calibration
                    # (k depends on where the object sits along the jaw and on the jaw angle)
                    f_meas = float(obs["tactile"][:, 0].sum(axis=(1, 2)).max())
                    if f_meas > 0.3 * f_use:          # only once the grasp is established (no first-touch windup)
                        step = float(np.clip((f_use / f_meas) ** TRACK_GAIN, 0.9, 1.1))
                        self._tau_scale = float(np.clip(self._tau_scale * step, 0.3, 2.0))
                tau = torque_for_force(f_use, self.k) * self._tau_scale if force is not None else 1.0
                action = np.r_[q, grip, tau].astype(np.float32)
                obs_in = obs
                obs, _, term, _trunc, info = e.step(action)
                self.force_trace.append((info["grip_force"], f_use if force is not None else np.nan))
                if record:
                    frames.append((obs_in, action, {**info, "phase": name}))
                if term or (max_steps and e.stats.steps >= max_steps):
                    return frames, info
            site, cur_yaw = pos, yaw
        # let it settle for success detection
        for _ in range(10):
            action = np.r_[q, OPEN, 1.0].astype(np.float32)
            obs_in = obs
            obs, _, term, _trunc, info = e.step(action)
            if record:
                frames.append((obs_in, action, {**info, "phase": "home"}))
            if term:
                break
        return frames, info



def e_tray():
    from .scene import TRAY
    return TRAY
