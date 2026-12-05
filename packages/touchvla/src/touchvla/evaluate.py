"""Closed-loop evaluation harness for any TouchVLA arm in tacsim (same outcome labels and CIs as everything else).

Force-output arms execute their force channel through the gripper's force->torque map:
  with touch input   closed-loop tracking on the measured pad force (same law as tacsim's expert)
  without touch      open loop (the hidden per-episode grip gain then shows up as force error)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tacsim.env import TacSimEnv
from tacsim.expert import TRACK_GAIN, torque_for_force

from .data import LiveObs, Norm
from .modeling import TouchVLAPolicy

K_N_PER_NM = 16.0


@dataclass
class ForceTracker:
    closed_loop: bool
    scale: float = 1.0

    def reset(self):
        self.scale = 1.0

    def torque(self, f_target: float, tactile: np.ndarray) -> float:
        if self.closed_loop:
            f_meas = float(tactile[:, 0].sum(axis=(1, 2)).max())
            if f_meas > 0.3 * f_target:
                step = float(np.clip((f_target / f_meas) ** TRACK_GAIN, 0.9, 1.1))
                self.scale = float(np.clip(self.scale * step, 0.3, 2.0))
        return float(np.clip(torque_for_force(f_target, K_N_PER_NM) * self.scale, 0.02, 1.0))


def task_for(env: TacSimEnv) -> str:
    from tacdata.export import task_text
    return task_text(env.inst.category)


def run_episodes(policy: TouchVLAPolicy, norm: Norm, tokenizer, seeds, split: str = "fragile",
                 tactile_noise: dict | None = None, device="cpu", max_steps: int = 400) -> pd.DataFrame:
    cfg = policy.config
    env = TacSimEnv(cameras=("front", "wrist"), image_size=128, split=split, tactile_noise=tactile_noise,
                    max_steps=max_steps)
    tracker = ForceTracker(closed_loop=cfg.uses_touch)
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        live = LiveObs(cfg, norm, tokenizer, device, task_for(env))
        policy.reset(); tracker.reset()
        queue, infer_ms, f_err = [], [], []
        done = False
        while not done:
            b = live(obs)                        # always update the tactile history, even mid-chunk
            if not queue:
                t0 = time.perf_counter()
                chunk = policy.predict_action_chunk(b)[0]                       # (chunk, 7[+1]) normalised
                if device == "mps":
                    torch.mps.synchronize()
                infer_ms.append(1000 * (time.perf_counter() - t0))
                act = norm.un("action", chunk[:, :7].float()).cpu().numpy()
                f = norm.un("force", chunk[:, 7:8].float()).cpu().numpy()[:, 0] if cfg.outputs_force else None
                queue = [(act[i], None if f is None else float(f[i])) for i in range(cfg.n_action_steps)]
            a, f_t = queue.pop(0)
            a = a.copy()
            if f_t is not None:
                a[6] = tracker.torque(max(f_t, 0.05), obs["tactile"])
                f_err.append(abs(info.get("grip_force", 0.0) - f_t))
            obs, _, term, trunc, info = env.step(a.astype(np.float32))
            done = term or trunc
        inst = info["instance"]
        rows.append(dict(seed=int(seed), category=inst["category"], outcome=info["outcome"],
                         peak_grip=info["peak_grip"], crush=inst["crush"], f_min=inst["f_min"],
                         overshoot=info["peak_grip"] / inst["crush"], steps=info["steps"],
                         infer_ms_p50=float(np.median(infer_ms)), force_err=float(np.mean(f_err)) if f_err else np.nan))
    return pd.DataFrame(rows)


def tails(df: pd.DataFrame) -> pd.DataFrame:
    """Success on the hidden-parameter tails where touch should matter: lowest-crush and highest-f_min quartiles."""
    out = []
    for name, mask in [("all", np.ones(len(df), bool)), ("low_crush_q1", df.crush <= df.crush.quantile(0.25)),
                       ("high_fmin_q4", df.f_min >= df.f_min.quantile(0.75))]:
        g = df[mask]
        out.append(dict(subset=name, n=len(g), success=(g.outcome == "success").mean(),
                        crushed=(g.outcome == "crushed").mean(), dropped=(g.outcome == "dropped").mean()))
    return pd.DataFrame(out)
