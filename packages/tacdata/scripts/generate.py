"""Generate a tacsim LeRobot v3 dataset.

usage: python scripts/generate.py --root data/tacsim-fragile-expert --n 1000 --mode privileged --split fragile
"""
import argparse
import json
import time

from tacdata.export import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--mode", default="privileged")
    ap.add_argument("--split", default="fragile")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--cameras", nargs="*", default=["front", "wrist"])
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--tactile_noise", default=None, help='JSON, e.g. {"noise_sd":0.05,"gain_sd":0.1,"dead_p":0.02}')
    ap.add_argument("--expert_noise", type=float, default=0.0, help="joint-target noise (rad) for imperfect demos")
    a = ap.parse_args()
    t = time.time()
    root = generate(a.root, a.repo_id or f"local/{a.root.rstrip('/').split('/')[-1]}", a.n, mode=a.mode, split=a.split,
                    seed0=a.seed0, cameras=tuple(a.cameras), image_size=a.image_size,
                    tactile_noise=json.loads(a.tactile_noise) if a.tactile_noise else None,
                    expert_noise=a.expert_noise)
    print(f"done: {root} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
