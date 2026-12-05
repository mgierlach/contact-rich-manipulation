"""Gymnasium environment: tactile SO-101 picks fragile retail items and places them on a tray.

Action (7): 6 joint-position targets (5 arm joints + gripper, rad) and a grip-torque limit in [0, 1]
(fraction of the servo's 2.94 N*m). The torque limit is how a policy chooses how hard to squeeze.

Observation (dict): 'state' joint positions (6) + gripper torque (1); 'tactile' (2 pads, 3 channels,
4 along, 3 across) in N; optional camera images. Hidden per-instance physics (mass, friction, softness,
crush force) are sampled at reset and exposed only through `info` (for privileged experts and evaluation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

from .ik import ARM_JOINTS, IK
from .objects import CATEGORIES, SPLIT_CATEGORIES, Instance, sample_instance
from .scene import CONTROL_HZ, PARK, TIMESTEP, TRAY, build_model
from .tactile import read_pads

TAU_MAX = 2.94
TAU_FREE = 0.15          # torque used while the jaw moves freely (no pad contact)
GRIP_RATE = 0.35         # rad/s: gripper target slew rate (servo speed setting); limits impact force
CONTACT_N = 0.05         # pad normal force that counts as contact
GRIP_GAIN_RANGE = (0.6, 1.4)  # hidden per-episode torque gain: hobby-servo current->torque calibration error
CRUSH_TAU = 0.05         # s: damage depends on low-pass-filtered (sustained) pad force, not 1-substep spikes
GRIPPER_KV, GRIPPER_DAMPING = 0.2, 0.05   # softer gripper servo so free closing speed ~0.5 rad/s
GRIPPER_ARMATURE = 0.002  # reflected inertia of the jaw (servo default 0.028 makes contact impacts dominate)
GRIPPER_KP = 50.0         # moderate position gain: stable with the small armature; the jaw is force-limited anyway
HOME_FACE = (0.13, -0.05, 0.085)  # home pose of the grasp_face site: high and behind the workspace
GRIP_OPEN = 1.2
WORKSPACE = dict(x=(0.18, 0.25), y=(-0.02, 0.10), yaw=(-0.5, 0.5))
TRAY_HALF = 0.05


@dataclass
class EpisodeStats:
    crushed: bool = False
    dropped: bool = False
    success: bool = False
    grasped_once: bool = False
    peak_grip: float = 0.0
    max_slip: float = 0.0
    steps: int = 0
    sim_error: bool = False
    events: list = field(default_factory=list)

    @property
    def outcome(self) -> str:
        """One label per episode, in priority order (also used as the failure label in datasets)."""
        if self.sim_error:
            return "sim_error"
        if self.crushed:
            return "crushed"
        if self.dropped:
            return "dropped"
        if self.success:
            return "success"
        return "not_grasped" if not self.grasped_once else "timeout"


class TacSimEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}  # noqa: RUF012 (gymnasium convention)

    def __init__(self, categories: list[str] | None = None, cameras: tuple[str, ...] = (), image_size: int = 96,
                 max_steps: int = 300, tactile_noise: dict | None = None,
                 grip_gain_range: tuple[float, float] = GRIP_GAIN_RANGE, split: str = "standard"):
        self.grip_gain_range = grip_gain_range
        self.split = split
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.categories = categories or list(SPLIT_CATEGORIES[split])
        self.cameras = cameras
        self.image_size = image_size
        self.max_steps = max_steps
        self.n_sub = round(1 / (CONTROL_HZ * TIMESTEP))
        self.ik = IK(self.m)
        self.ik_face = IK(self.m, "grasp_face")
        self.renderer = mujoco.Renderer(self.m, image_size, image_size) if cameras else None
        self.tactile_noise = tactile_noise or {}
        self.arm_qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in ARM_JOINTS + ["gripper"]])
        self.grip_act = self.m.actuator("gripper").id
        self.pad_geoms = {p: {self.m.geom(f"{p}_t{i}{j}").id for i in range(3) for j in range(4)} for p in ("fixed", "moving")}
        lo = np.concatenate([self.m.actuator_ctrlrange[:, 0], [0.0]]).astype(np.float32)
        hi = np.concatenate([self.m.actuator_ctrlrange[:, 1], [1.0]]).astype(np.float32)
        self.action_space = gym.spaces.Box(lo, hi, dtype=np.float32)
        spaces = {"state": gym.spaces.Box(-np.inf, np.inf, (7,), np.float32),
                  "tactile": gym.spaces.Box(-np.inf, np.inf, (2, 3, 4, 3), np.float32)}
        for c in cameras:
            spaces[f"image_{c}"] = gym.spaces.Box(0, 255, (image_size, image_size, 3), np.uint8)
        self.observation_space = gym.spaces.Dict(spaces)
        # gripper servo: separate speed from force (like force-limited industrial grippers)
        self.m.actuator_gainprm[self.grip_act, 0] = GRIPPER_KP
        self.m.actuator_biasprm[self.grip_act, 1] = -GRIPPER_KP
        self.m.actuator_biasprm[self.grip_act, 2] = -GRIPPER_KV
        self.m.dof_damping[self.m.jnt_dofadr[self.m.joint("gripper").id]] = GRIPPER_DAMPING
        self.m.dof_armature[self.m.jnt_dofadr[self.m.joint("gripper").id]] = GRIPPER_ARMATURE
        q_home, err = self.ik_face.solve_best(np.array(HOME_FACE), 0.0)
        assert err < 3e-3, f"home pose unreachable ({err:.4f} m)"
        self.home = np.r_[q_home, GRIP_OPEN]
        self._default_inertia = self.m.body_inertia.copy()
        self._geom_mask = {g: (int(self.m.geom_contype[g]), int(self.m.geom_conaffinity[g])) for g in range(self.m.ngeom)}
        self._default_mass = self.m.body_mass.copy()

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        mujoco.mj_resetData(self.m, self.d)
        cat = options.get("category") or self.categories[int(rng.integers(len(self.categories)))]
        self.inst: Instance = options.get("instance") or sample_instance(cat, rng, self.split)
        self.grip_gain = float(options.get("grip_gain", rng.uniform(*self.grip_gain_range)))
        self.obj = self.m.body(f"obj_{cat}").id
        self.obj_geom = self.m.geom(f"obj_{cat}").id     # visible geom
        self.obj_geoms = set(np.flatnonzero(self.m.geom_bodyid == self.obj).tolist())
        self.obj_qadr = self.m.jnt_qposadr[self.m.body_jntadr[self.obj]]
        # hidden physics
        self.m.body_mass[:] = self._default_mass
        self.m.body_inertia[:] = self._default_inertia
        scale = self.inst.mass / self._default_mass[self.obj]
        self.m.body_mass[self.obj] = self.inst.mass
        self.m.body_inertia[self.obj] = self._default_inertia[self.obj] * scale
        for g in self.obj_geoms:
            self.m.geom_friction[g, 0] = self.inst.mu
            self.m.geom_solref[g, 0] = self.inst.soft
        self.m.geom_rgba[self.obj_geom] = CATEGORIES[cat].rgba
        # park every object (no collisions, no gravity), then place the active one
        for i, name in enumerate(CATEGORIES):
            b = self.m.body(f"obj_{name}").id
            a = self.m.jnt_qposadr[self.m.body_jntadr[b]]
            self.d.qpos[a:a + 7] = [PARK[0] + 0.3 * i, PARK[1], PARK[2] + 0.2, 1, 0, 0, 0]
            active = b == self.obj
            for g in np.flatnonzero(self.m.geom_bodyid == b):
                self.m.geom_contype[g] = self._geom_mask[g][0] if active else 0
                self.m.geom_conaffinity[g] = self._geom_mask[g][1] if active else 0
            self.m.body_gravcomp[b] = 0.0 if active else 1.0
        x = rng.uniform(*WORKSPACE["x"]); y = rng.uniform(*WORKSPACE["y"]); yaw = rng.uniform(*WORKSPACE["yaw"])
        self.d.qpos[self.obj_qadr:self.obj_qadr + 7] = [x, y, self.half_height() + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qpos[self.arm_qadr] = self.home
        self.d.ctrl[:] = self.home
        self._grip_target = self.home[5]
        self.m.actuator_forcerange[self.grip_act] = (-TAU_MAX, TAU_MAX)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(60):  # settle
            mujoco.mj_step(self.m, self.d)
        self.stats = EpisodeStats()
        self._grasp_offset = None
        self._contact_latch = False
        self._was_lifted = False
        self._grip_lp = np.zeros(2)
        return self._obs(), self._info()

    def half_height(self) -> float:
        c = CATEGORIES[self.inst.category]
        if c.geom == "box":
            return c.size[2]
        return c.size[1] if c.geom == "cylinder" else c.size[0]

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.asarray(action, dtype=float)
        a6 = np.clip(a[:6], self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        self.d.ctrl[:5] = a6[:5]
        tau = float(np.clip(a[6], 0, 1)) * TAU_MAX * self.grip_gain
        dmax = GRIP_RATE * TIMESTEP
        # no wind-up: if the internal target lags behind the actual jaw in the commanded direction, snap it
        q_jaw = float(self.d.qpos[self.arm_qadr[5]])
        if (a6[5] - self._grip_target) * (q_jaw - self._grip_target) > 0:
            self._grip_target = q_jaw
        if a6[5] > q_jaw + 0.05:          # commanded to open: release the contact latch
            self._contact_latch = False
        for _ in range(self.n_sub):
            self._grip_target += float(np.clip(a6[5] - self._grip_target, -dmax, dmax))
            self.d.ctrl[5] = self._grip_target
            # once the pads touch while closing, keep the commanded limit (latched) to avoid contact chatter
            self._contact_latch |= bool(self.pad_normal_sums().max() > CONTACT_N)
            lim = tau if self._contact_latch else max(tau, TAU_FREE)
            self.m.actuator_forcerange[self.grip_act] = (-lim, lim)
            mujoco.mj_step(self.m, self.d)
            if not np.isfinite(self.d.qacc).all() or np.abs(self.d.qvel).max() > 1e3:
                # numerical blow-up: end the episode and label it, rather than continuing on garbage state
                self.stats.sim_error = True
                self.stats.events.append(("sim_error", self.stats.steps))
                break
            self._update_events()
            if self.stats.crushed:
                break
        self.stats.steps += 1
        obs = self._obs()
        if not self.stats.sim_error:
            self._check_success()
        terminated = self.stats.crushed or self.stats.success or self.stats.dropped or self.stats.sim_error
        truncated = self.stats.steps >= self.max_steps
        return obs, self._reward(), terminated, truncated, self._info()

    def pad_normal_sums(self) -> np.ndarray:
        tac = read_pads(self.m, self.d)
        return tac[:, 0].sum(axis=(1, 2))

    def object_contacts(self) -> tuple[bool, bool, bool]:
        """(touching fixed pad, touching moving pad, touching table)."""
        f = mv = tb = False
        table = self.m.geom("table").id
        for c in self.d.contact[: self.d.ncon]:
            pair = {c.geom1, c.geom2}
            mine = pair & self.obj_geoms
            if not mine:
                continue
            other = (pair - mine) or mine
            o = next(iter(other))
            f |= o in self.pad_geoms["fixed"]; mv |= o in self.pad_geoms["moving"]; tb |= o == table
        return f, mv, tb

    def _update_events(self):
        s = self.stats
        normals = self.pad_normal_sums()
        alpha = TIMESTEP / (CRUSH_TAU + TIMESTEP)
        self._grip_lp += alpha * (normals - self._grip_lp)
        grip = float(self._grip_lp.max())
        s.peak_grip = max(s.peak_grip, grip)
        if grip > self.inst.crush and not s.crushed:
            s.crushed = True
            s.events.append(("crush", s.steps, round(grip, 2)))
            self.m.geom_rgba[self.obj_geom] = (0.25, 0.2, 0.2, 1)
        f, mv, tb = self.object_contacts()
        held = f and mv and not tb
        site = self.d.site_xpos[self.m.site("gripperframe").id]
        objp = self.d.xpos[self.obj]
        if held:
            s.grasped_once = True
            off = objp - site
            if self._grasp_offset is None:
                self._grasp_offset = off.copy()
            s.max_slip = max(s.max_slip, float(np.linalg.norm(off - self._grasp_offset)))
        elif not (f or mv):
            self._grasp_offset = None
        # drop: was lifted, now falling/back on the table outside the tray without being held
        if s.grasped_once and not (f or mv) and not self._in_tray(objp) and objp[2] < self.half_height() + 0.005 \
                and self._was_lifted and not s.dropped:
            s.dropped = True
            s.events.append(("drop", s.steps))
        self._was_lifted = self._was_lifted or (held and objp[2] > self.half_height() + 0.02)

    def _in_tray(self, p) -> bool:
        return abs(p[0] - TRAY[0]) < TRAY_HALF and abs(p[1] - TRAY[1]) < TRAY_HALF

    def _check_success(self):
        if self.stats.crushed or self.stats.success:
            return
        p = self.d.xpos[self.obj]
        f, mv, tb = self.object_contacts()
        speed = np.linalg.norm(self.d.cvel[self.obj][3:])
        if self._in_tray(p) and tb and not (f or mv) and speed < 0.02:
            self.stats.success = True

    def _reward(self) -> float:
        # sparse by default; dense shaping lives in griprl
        return float(self.stats.success) - float(self.stats.crushed) - 0.5 * float(self.stats.dropped)

    # ------------------------------------------------------------------ obs / info
    def _obs(self) -> dict:
        tac = read_pads(self.m, self.d).astype(np.float32)
        if self.tactile_noise:
            tac = apply_tactile_noise(tac, self.tactile_noise, self.np_random)
        state = np.concatenate([self.d.qpos[self.arm_qadr], [self.d.actuator_force[self.grip_act]]]).astype(np.float32)
        obs = {"state": state, "tactile": tac}
        for c in self.cameras:
            self.renderer.update_scene(self.d, camera=c)
            obs[f"image_{c}"] = self.renderer.render().copy()
        return obs

    def _info(self) -> dict:
        s = self.stats
        return dict(instance=self.inst.as_dict(), split=self.split, grip_gain=self.grip_gain, outcome=s.outcome, success=s.success, crushed=s.crushed, dropped=s.dropped,
                    sim_error=s.sim_error,
                    peak_grip=s.peak_grip, max_slip=s.max_slip, grip_force=float(self.pad_normal_sums().max()),
                    object_pos=self.d.xpos[self.obj].copy(), steps=s.steps)

    def render(self, camera: str = "front", size: tuple[int, int] = (480, 640)):
        r = mujoco.Renderer(self.m, *size)
        r.update_scene(self.d, camera=camera)
        img = r.render().copy()
        r.close()
        return img


def apply_tactile_noise(tac: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Sensor realism layer: gaussian noise, gain drift per taxel, saturation, dead taxels."""
    out = tac.copy()
    if "gain_sd" in cfg:
        out *= 1 + cfg["gain_sd"] * rng.standard_normal(out.shape[:1] + (1,) + out.shape[2:])
    if "noise_sd" in cfg:
        out += cfg["noise_sd"] * rng.standard_normal(out.shape)
    if "saturation" in cfg:
        out = np.clip(out, -cfg["saturation"], cfg["saturation"])
    if cfg.get("dead_p", 0) > 0:
        dead = rng.random(out.shape[:1] + (1,) + out.shape[2:]) < cfg["dead_p"]
        out = np.where(dead, 0.0, out)
    return out.astype(np.float32)
