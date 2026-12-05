"""Closed-loop comparison on held-out fragile instances:
vision_only (open loop) | force loop (category target) | lift-probe (learned touch) | privileged (oracle).

usage: python scripts/eval_controllers.py --estimator results/fmin_estimator.pkl --n 300 --out results/controllers.csv
"""
import argparse
import time

import pandas as pd
from gripforce.controller import LiftProbe
from tacsim.env import TacSimEnv
from tacsim.evaluate import outcome_table
from tacsim.expert import ScriptedExpert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=50_000)     # disjoint from the dataset seeds
    ap.add_argument("--split", default="fragile")
    ap.add_argument("--out", default="results/controllers.csv")
    ap.add_argument("--probe_q", type=float, nargs="*", default=None,
                    help="only run lift_probe arms at these force quantiles (0 = aim at f_hat)")
    a = ap.parse_args()
    env = TacSimEnv(split=a.split)
    probe = LiftProbe(a.estimator, env)
    arms = {"vision_only": ("vision_only", None), "force_loop": ("tactile_reactive", None),
            "lift_probe": ("tactile_reactive", probe), "privileged": ("privileged", None)}
    if a.probe_q is not None:
        arms = {f"lift_probe_q{q:g}": ("tactile_reactive", LiftProbe(a.estimator, env, force_q=q)) for q in a.probe_q}
    rows = []
    for arm, (mode, hook) in arms.items():
        t = time.time()
        for i in range(a.n):
            env.reset(seed=a.seed0 + i)
            if hook is not None:
                hook.reset()
            ex = ScriptedExpert(env, mode, force_hook=hook)
            _, info = ex.rollout(record=False)
            inst = info["instance"]
            rows.append(dict(arm=arm, seed=a.seed0 + i, category=inst["category"], outcome=info["outcome"],
                             peak_grip=info["peak_grip"], f_min=inst["f_min"], crush=inst["crush"],
                             f_hat=getattr(hook, "f_hat", None) if hook else None))
        print(f"{arm}: {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(outcome_table(df, ["arm"]).round(3).to_string(index=False))
    print(outcome_table(df, ["arm", "category"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
