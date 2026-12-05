"""GripForceEnv: RL decides the grip force; a scripted planner moves the arm.

Base policy: tacsim's ScriptedExpert in "vision_only" mode (category-average force target, open-loop torque).
At every force-controlled step (close, lift, carry, lower) the agent outputs a ∈ [-1, 1], applied as a
multiplicative correction to the category target: f = f_cat * RANGE**a  (RANGE = 3, so ×1/3 to ×3).
Ablating `tactile` changes only what the agent observes, not the actuation.

Reward
  sparse: +1 success, -1 crushed, -1 dropped, -0.5 any other failure (terminal only)
  dense:  sparse + per-step shaping with privileged instance knowledge (standard in sim RL):
          -0.02 * max(0, grip/crush - 0.7)   (pressing towards the crush force)
          -0.02 * slip increase (mm)
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from tacsim.env import TacSimEnv
from tacsim.expert import ScriptedExpert
from tacsim.objects import SPLIT_CATEGORIES

FORCE_PHASES = ["close", "lift", "carry", "lower"]
RANGE = 3.0
TERMINAL = {"success": 1.0, "crushed": -1.0, "dropped": -1.0}


class GripForceEnv(gym.Env):
    metadata = {"render_modes": []}  # noqa: RUF012 (gymnasium convention)

    def __init__(self, split: str = "fragile", tactile: bool = True, reward: str = "sparse",
                 tactile_noise: dict | None = None, seed_offset: int = 0, force_range: float = RANGE,
                 avoid_penalty: float = -0.5):
        self.sim = TacSimEnv(split=split, tactile_noise=tactile_noise)
        self.cats = SPLIT_CATEGORIES[split]
        self.tactile, self.reward_mode, self.seed_offset = tactile, reward, seed_offset
        # v2 (2026-12-05): avoid_penalty=-1 removes the cheap "under-grip and time out" exit; force_range=2 limits the
        # damage done by early exploration
        self.force_range, self.avoid_penalty = force_range, avoid_penalty
        n = len(self.cats) + len(FORCE_PHASES) + 4 + (12 if tactile else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self._episode = 0

    # ---------------------------------------------------------------- observation
    def _features(self, phase: str, k: int, obs: dict, f_cmd: float) -> np.ndarray:
        cat = np.array([c == self.sim.inst.category for c in self.cats], dtype=np.float32)
        ph = np.array([p == phase for p in FORCE_PHASES], dtype=np.float32)
        st = obs["state"]
        prop = np.array([min(k, 60) / 60.0, st[5], st[6], np.log(max(f_cmd, 1e-3))], dtype=np.float32)
        parts = [cat, ph, prop]
        if self.tactile:
            t = obs["tactile"]                              # (pad, ch, along, across)
            s = t.sum(axis=(2, 3))                          # (pad, ch): normal, shear_across, shear_along
            d = s - self._close_ref if self._close_ref is not None else s * 0
            parts.append(np.concatenate([s.reshape(-1), d.reshape(-1)]).astype(np.float32))
        return np.concatenate(parts)

    n_uncontrollable = 0

    def _advance(self, override):
        """Send the force override, run until the next force-controlled step or the end of the episode."""
        try:
            phase, k, obs, f_cmd = self._gen.send(override)
            if phase == "close":
                self._close_ref = obs["tactile"].sum(axis=(2, 3))
            self._cur = (phase, k, obs, f_cmd)
            self._f_cat = f_cmd if self._f_cat is None else self._f_cat
            return False, None
        except StopIteration as stop:
            return True, stop.value[1]

    # ---------------------------------------------------------------- gym API
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(1 << 30))
        for attempt in range(10):
            # an instance can end (e.g. crushed by the open-loop close) before the first force decision; the agent has
            # no say in it, so resample deterministically and count it instead of crashing the vector env
            self.sim.reset(seed=s + self.seed_offset + attempt * 1_000_003, options=options)
            self.expert = ScriptedExpert(self.sim, "vision_only")
            self._gen = self.expert.rollout_gen(record=False)
            self._close_ref, self._f_cat, self._last_slip = None, None, 0.0
            try:
                phase, k, obs, f_cmd = next(self._gen)
                break
            except StopIteration:
                self.n_uncontrollable += 1
        else:
            raise RuntimeError("10 consecutive instances ended before the first force decision")
        self._cur, self._f_cat = (phase, k, obs, f_cmd), f_cmd
        return self._features(*self._cur), {"category": self.sim.inst.category}

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        f = self._f_cat * self.force_range ** a
        done, info = self._advance(f)
        r = 0.0
        if self.reward_mode == "dense":
            st = self.sim.stats
            grip = float(self.sim._grip_lp.max())
            r -= 0.02 * max(0.0, grip / self.sim.inst.crush - 0.7)
            r -= 0.02 * max(0.0, (st.max_slip - self._last_slip) * 1000)
            self._last_slip = st.max_slip
        if done:
            r += TERMINAL.get(info["outcome"], self.avoid_penalty)
            return np.zeros(self.observation_space.shape, np.float32), r, True, False, \
                {"outcome": info["outcome"], "category": info["instance"]["category"], "force": f}
        return self._features(*self._cur), r, False, False, {"force": f}
