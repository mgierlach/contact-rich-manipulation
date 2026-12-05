"""Lift-probe grip controller: grasp at the category-level force, feel the load during the first frames of the
lift, estimate this instance's minimum hold force with a learned model, then re-target the grip force.

Plugs into tacsim's ScriptedExpert as `force_hook` (use mode="tactile_reactive" for the closed force loop).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from tacsim.expert import FORCE_Q
from tacsim.objects import category_mean

from .features import CATS, LIFT_K, snapshot


def online_features(category: str, close_obs: dict, lift_obs: list[dict]) -> dict:
    row = {f"cat_{c}": float(c == category) for c in CATS}
    row.update(snapshot(close_obs["tactile"], close_obs["state"], "close"))
    lift = [snapshot(o["tactile"], o["state"], "lift") for o in lift_obs]
    for k in lift[0]:
        v = np.array([d[k] for d in lift])
        row[f"{k}_mean"], row[f"{k}_last"] = float(v.mean()), float(v[-1])
    for p in range(2):
        row[f"dshear_along_{p}"] = row[f"lift_shear_along_{p}_last"] - row[f"close_shear_along_{p}"]
    row["dshear_along_sum"] = row["dshear_along_0"] + row["dshear_along_1"]
    tot_n = row["lift_normal_0_last"] + row["lift_normal_1_last"]
    row["friction_use"] = abs(row["dshear_along_sum"]) / max(tot_n, 1e-6)
    return row


class LiftProbe:
    def __init__(self, model_path: str | Path, env, force_q: float = FORCE_Q):
        with open(model_path, "rb") as f:
            blob = pickle.load(f)
        self.model, self.cols, self.env, self.force_q = blob["model"], blob["cols"], env, force_q
        self.reset()

    def reset(self):
        self.close_obs, self.lift_obs, self.target, self.f_hat = None, [], None, None

    def __call__(self, phase: str, k: int, obs: dict, f_cmd: float) -> float:
        if self.target is not None:
            return self.target
        if phase == "close":
            self.close_obs = obs
        elif phase == "lift" and self.close_obs is not None:
            self.lift_obs.append(obs)
            if len(self.lift_obs) == LIFT_K:
                cat = self.env.inst.category
                x = pd.DataFrame([online_features(cat, self.close_obs, self.lift_obs)])[self.cols]
                self.f_hat = float(np.exp(self.model.predict(x)[0]))
                hi = 0.7 * category_mean(cat, self.env.split).crush       # crush is not observable: category prior
                lo = min(self.f_hat, hi)
                self.target = float(np.exp(np.log(lo) + self.force_q * (np.log(hi) - np.log(lo))))
                return self.target
        return f_cmd
