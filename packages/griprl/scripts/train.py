"""Train PPO or SAC on GripForceEnv; log held-out learning curves and a final 300-episode evaluation.

usage: python scripts/train.py --algo ppo --tactile 1 --reward sparse --seed 0 --steps 300000 --out runs/ppo_t1_sparse_s0
"""
import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from griprl.env import GripForceEnv
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

EVAL_SEED0, FINAL_SEED0 = 70_000, 50_000      # disjoint held-out instance seeds


def evaluate(model, tactile: bool, n: int, seed0: int, split: str = "fragile", force_range: float = 3.0,
             avoid_penalty: float = -0.5) -> pd.DataFrame:
    env = GripForceEnv(split=split, tactile=tactile, force_range=force_range, avoid_penalty=avoid_penalty)
    rows = []
    for i in range(n):
        o, _ = env.reset(seed=seed0 + i)
        done, forces = False, []
        while not done:
            a, _ = model.predict(o, deterministic=True)
            o, _, done, _, info = env.step(a)
            forces.append(info["force"])
        rows.append(dict(seed=seed0 + i, category=info["category"], outcome=info["outcome"],
                         mean_force_factor=float(np.mean(forces)) / env._f_cat))
    return pd.DataFrame(rows)


class CurveCallback(BaseCallback):
    def __init__(self, every: int, n: int, tactile: bool, out: Path):
        super().__init__()
        self.every, self.n, self.tactile, self.out, self.next, self.rows = every, n, tactile, out, every, []

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            d = evaluate(self.model, self.tactile, self.n, EVAL_SEED0, **self.env_kw)
            c = collections.Counter(d.outcome)
            row = dict(steps=self.num_timesteps, **{k: c.get(k, 0) / self.n for k in
                       ["success", "crushed", "dropped", "timeout", "not_grasped"]})
            self.rows.append(row)
            pd.DataFrame(self.rows).to_csv(self.out / "curve.csv", index=False)
            print(json.dumps(row), flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], required=True)
    ap.add_argument("--tactile", type=int, choices=[0, 1], required=True)
    ap.add_argument("--reward", choices=["sparse", "dense"], default="sparse")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n_envs", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=50_000)
    ap.add_argument("--eval_n", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force_range", type=float, default=3.0)
    ap.add_argument("--avoid_penalty", type=float, default=-0.5)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)))
    kw = dict(tactile=bool(a.tactile), reward=a.reward, force_range=a.force_range, avoid_penalty=a.avoid_penalty)
    venv = make_vec_env(GripForceEnv, n_envs=a.n_envs, seed=a.seed * 1000 + 1, env_kwargs=kw, vec_env_cls=SubprocVecEnv)
    if a.algo == "ppo":
        model = PPO("MlpPolicy", venv, n_steps=256, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                    gae_lambda=0.95, ent_coef=0.0, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, verbose=0,
                    device="cpu")
    else:
        model = SAC("MlpPolicy", venv, learning_rate=3e-4, buffer_size=200_000, batch_size=256, learning_starts=2_000,
                    train_freq=1, gradient_steps=1, gamma=0.99, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed,
                    verbose=0, device="cpu")
    t = time.time()
    cb = CurveCallback(a.eval_every, a.eval_n, bool(a.tactile), out)
    cb.env_kw = dict(force_range=a.force_range, avoid_penalty=a.avoid_penalty)
    model.learn(a.steps, callback=cb)
    model.save(out / "model")
    final = evaluate(model, bool(a.tactile), 300, FINAL_SEED0, force_range=a.force_range,
                     avoid_penalty=a.avoid_penalty)
    final.to_csv(out / "final_eval.csv", index=False)
    c = final.outcome.value_counts(normalize=True).round(3).to_dict()
    print(f"done {out.name} in {time.time() - t:.0f}s final {c}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
