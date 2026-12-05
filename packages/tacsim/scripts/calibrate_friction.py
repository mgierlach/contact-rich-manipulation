"""Measure the simulator's grasp-friction efficiency eta = mu_eff / mu.

Hold at a fixed grip force F (closed loop, gain 1), bisect the object mass at which pick-and-place stops
succeeding. mu_eff = m_max * g / (2 F). eta < 1 means the sim needs more grip than the textbook
two-finger model, because of point-contact taxels, soft-contact creep and lift and carry accelerations.
"""
import dataclasses

import numpy as np
import pandas as pd
import tacsim.expert as X
from tacsim.env import TacSimEnv
from tacsim.objects import sample_instance

F = 2.0
env = TacSimEnv(grip_gain_range=(1.0, 1.0))


def holds(cat, mu, mass, seed):
    inst = dataclasses.replace(sample_instance(cat, np.random.default_rng(seed)), mass=float(mass), mu=mu, crush=1e9)
    env.reset(seed=seed, options={"category": cat, "instance": inst, "grip_gain": 1.0})
    ex = X.ScriptedExpert(env, "privileged")
    ex.target_force = lambda: F
    _, info = ex.rollout(record=False)
    return info["outcome"] == "success"


rows = []
for cat in ["box", "egg_carton", "crisps_bag", "fruit", "bottle"]:
    for mu in [0.3, 0.5, 0.8]:
        for seed in range(3):
            lo, hi = 0.005, 2 * mu * F / 9.81 * 1.5          # hi: 1.5x the textbook limit
            for _ in range(7):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if holds(cat, mu, mid, seed) else (lo, mid)
            m = np.sqrt(lo * hi)
            rows.append(dict(category=cat, mu=mu, seed=seed, m_max=m, eta=m * 9.81 / (2 * F) / mu))
d = pd.DataFrame(rows)
d.to_csv("results/friction_calibration.csv", index=False)
print(d.groupby(["category", "mu"]).eta.agg(["mean", "std"]).round(2).to_string())
print(d.groupby("category").eta.agg(["mean", "std", "min"]).round(2).to_string())
