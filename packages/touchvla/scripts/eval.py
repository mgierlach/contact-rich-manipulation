"""Closed-loop eval of a trained TouchVLA arm in tacsim on held-out instances (seeds 50,000+).

usage: python scripts/eval.py --ckpt runs/V+T_in+F_out_s0 --n 100 [--split fragile] [--tactile_noise '{...}']
"""
import argparse
import json
from pathlib import Path

import torch
from tacsim.evaluate import outcome_table
from touchvla.data import Norm
from touchvla.evaluate import run_episodes, tails
from touchvla.modeling import TouchVLAPolicy
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--split", default="fragile")
    ap.add_argument("--tactile_noise", default=None)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ck = Path(a.ckpt)
    policy = TouchVLAPolicy.from_pretrained(ck).to(a.device).eval()
    policy.config.device = a.device
    norm = Norm.load(ck / "norm.json")
    tok = AutoTokenizer.from_pretrained(policy.config.vlm_model_name)
    df = run_episodes(policy, norm, tok, range(a.seed0, a.seed0 + a.n), split=a.split, device=a.device,
                      tactile_noise=json.loads(a.tactile_noise) if a.tactile_noise else None)
    tag = f"_{a.tag}" if a.tag else ""
    df.to_csv(ck / f"eval_{a.split}{tag}.csv", index=False)
    print(outcome_table(df.assign(arm=policy.config.tactile_mode + "|" + policy.config.force_out), by=["arm"]).to_string())
    print(outcome_table(df, by=["category"]).to_string())
    print(tails(df).round(3).to_string(index=False))
    print(f"inference p50 {df.infer_ms_p50.median():.0f} ms per chunk on {a.device}")


if __name__ == "__main__":
    main()
