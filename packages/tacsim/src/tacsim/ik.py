"""Damped-least-squares IK for top-down grasps on the SO-101 (5 arm joints).

Targets: gripper site position, approach axis (site +x) pointing straight down, and closing axis
(site +z) at a given yaw in the horizontal plane. Position + pitch + yaw = 5 constraints for 5 joints.
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SITE = "gripperframe"


class IK:
    def __init__(self, m: mujoco.MjModel, site: str = SITE):
        self.m = m
        self.d = mujoco.MjData(m)
        self.site = m.site(site).id
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self.lo = np.array([m.jnt_range[m.joint(j).id][0] for j in ARM_JOINTS])
        self.hi = np.array([m.jnt_range[m.joint(j).id][1] for j in ARM_JOINTS])

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # needed by mj_jacSite
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, yaw: float, q0: np.ndarray, iters: int = 200, tol: float = 1e-4,
              w_rot: float = 0.05, damping: float = 1e-4) -> tuple[np.ndarray, float]:
        """Return (q, position error in m). Rotation residuals are scaled by w_rot (m per rad)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        down = np.array([0.0, 0.0, -1.0])
        close = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            e_pos = np.asarray(pos) - p
            # orientation error: rotate site x onto 'down' and site z onto 'close' (both small-angle cross terms)
            e_rot = np.cross(R[:, 0], down) + np.cross(R[:, 2], close)
            if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], w_rot * jr[:, self.dadr]])
            e = np.concatenate([e_pos, w_rot * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        p, _ = self.fk(q)
        return q, float(np.linalg.norm(np.asarray(pos) - p))

    def solve_best(self, pos, yaw: float, q0: np.ndarray | None = None, tol_m: float = 2e-3) -> tuple[np.ndarray, float]:
        """Warm start from q0 if it converges; otherwise restart from top-down seeds (pan towards the target,
        a few shoulder/elbow pairs, wrist flexed down) and keep the best solution."""
        best = (None, np.inf, -np.inf)
        seeds = [] if q0 is None else [np.asarray(q0, float)]
        pan = float(np.arctan2(pos[1], pos[0]))
        seeds += [np.array([pan, lift, elbow, 1.2, 1.58]) for lift in (-0.4, 0.0, 0.4) for elbow in (0.0, 0.5, 1.0)]
        for s in seeds:
            q, err = self.solve(pos, yaw, s)
            down = -self.fk(q)[1][2, 0]
            score = err + 0.01 * (1 - down)
            if score < best[1]:
                best = (q, score, err)
            if err < tol_m and down > 0.99:
                break
        return best[0], best[2]
