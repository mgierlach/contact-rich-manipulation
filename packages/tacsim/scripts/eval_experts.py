"""Roll out scripted experts and report outcomes per category.

usage: python scripts/eval_experts.py --modes privileged vision_only tactile_reactive --n 200 --out results/experts.csv
"""
import argparse
import time

import pandas as pd
from tacsim.env import TacSimEnv
from tacsim.evaluate import outcome_table
from tacsim.expert import ScriptedExpert

ap = argparse.ArgumentParser()
ap.add_argument("--modes", nargs="+", default=["privileged", "vision_only", "tactile_reactive"])
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed0", type=int, default=10_000)
ap.add_argument("--out", default="results/experts.csv")
ap.add_argument("--split", default="standard")
a = ap.parse_args()

env = TacSimEnv(split=a.split)
rows = []
for mode in a.modes:
    t = time.time()
    for i in range(a.n):
        env.reset(seed=a.seed0 + i)            # same instances for every mode
        ex = ScriptedExpert(env, mode)
        _, info = ex.rollout(record=False)
        inst = info["instance"]
        rows.append(dict(mode=mode, seed=a.seed0 + i, grip_gain=info["grip_gain"], category=inst["category"], outcome=info["outcome"],
                         peak_grip=info["peak_grip"], max_slip=info["max_slip"], steps=info["steps"],
                         target_force=ex.target_force(), f_min=inst["f_min"], crush=inst["crush"]))
    print(f"{mode}: {a.n} episodes in {time.time() - t:.0f}s", flush=True)
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
pd.set_option("display.width", 200)
print(outcome_table(df, ["mode"]).round(3).to_string(index=False))
print(outcome_table(df, ["mode", "category"]).round(2).to_string(index=False))
