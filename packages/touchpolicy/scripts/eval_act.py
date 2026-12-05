"""Closed-loop evaluation of a trained ACT policy in tacsim on held-out instances.

usage: python scripts/eval_act.py --ckpt ../../runs/act_vision_touch_s0 --n 100 --split fragile --seed0 50000
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from tacsim.env import TacSimEnv
from tacsim.evaluate import outcome_table
from touchpolicy.common import ENV, device, grip_from_log


def obs_to_batch(obs: dict, cams, touch: bool) -> dict:
    b = {f"observation.images.{c}": torch.from_numpy(obs[f"image_{c}"]).permute(2, 0, 1).float().div(255).unsqueeze(0)
         for c in cams}
    b["observation.state"] = torch.from_numpy(obs["state"]).float().unsqueeze(0)
    if touch:
        tac = obs["tactile"]
        b[ENV] = torch.from_numpy(np.concatenate([tac.reshape(-1), tac[:, 0].sum(axis=(1, 2))])).float().unsqueeze(0)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="fragile")
    ap.add_argument("--seed0", type=int, default=50_000)      # disjoint from training seeds
    ap.add_argument("--tactile_noise", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ensemble", type=float, default=None,
                    help="temporal ensembling coefficient (ACT paper: 0.01): replan every step, blend chunks")
    ap.add_argument("--n_action_steps", type=int, default=None, help="override executed steps per chunk")
    a = ap.parse_args()
    ck = Path(a.ckpt)
    meta = json.loads((ck / "train_meta.json").read_text())
    policy = ACTPolicy.from_pretrained(ck).to(device()).eval()
    if a.ensemble is not None:
        policy.config.temporal_ensemble_coeff, policy.config.n_action_steps = a.ensemble, 1
        policy.temporal_ensembler = ACTTemporalEnsembler(a.ensemble, policy.config.chunk_size)
    elif a.n_action_steps is not None:
        policy.config.n_action_steps = a.n_action_steps
    with open(ck / "stats.pkl", "rb") as f:
        stats = pickle.load(f)
    pre, post = make_act_pre_post_processors(policy.config, dataset_stats=stats)
    touch = ENV in policy.config.input_features
    cams = tuple(meta["cameras"])
    env = TacSimEnv(cameras=cams, image_size=meta["image_size"], split=a.split,
                    tactile_noise=json.loads(a.tactile_noise) if a.tactile_noise else None)
    rows, t0 = [], time.time()
    for i in range(a.n):
        obs, info = env.reset(seed=a.seed0 + i)
        policy.reset()
        done = False
        while not done:
            with torch.no_grad():
                act = post(policy.select_action(pre(obs_to_batch(obs, cams, touch))))
                if meta.get("grip_log"):
                    act = grip_from_log(act)
            obs, _, term, trunc, info = env.step(act.squeeze(0).cpu().numpy())
            done = term or trunc
        inst = info["instance"]
        rows.append(dict(ckpt=ck.name, variant=meta["variant"], ensemble=a.ensemble,
                         n_action_steps=policy.config.n_action_steps, train_seed=meta["seed"], seed=a.seed0 + i,
                         category=inst["category"], outcome=info["outcome"], peak_grip=info["peak_grip"],
                         crush=inst["crush"], f_min=inst["f_min"], grip_gain=info["grip_gain"], steps=info["steps"]))
    df = pd.DataFrame(rows)
    df.to_csv(ck / f"eval_{a.split}{a.tag}.csv", index=False)
    print(f"{ck.name}: {a.n} episodes in {time.time() - t0:.0f}s")
    print(outcome_table(df, ["variant"]).round(3).to_string(index=False))
    print(outcome_table(df, ["variant", "category"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
