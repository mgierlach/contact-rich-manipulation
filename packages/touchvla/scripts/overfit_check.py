"""Overfit check: on the training frames, does the fine-tuned checkpoint reproduce the actions and the force chunk
much better than the untouched pretrained model? Also exercises save -> from_pretrained.

usage: python scripts/overfit_check.py --ckpt runs/overfit --data <dataset> --n 32
"""
import argparse
import json
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from touchvla.build import make_policy
from touchvla.data import Norm, delta_timestamps, success_episodes, train_batch
from touchvla.modeling import TouchVLAPolicy
from transformers import AutoTokenizer


def errors(policy, b, n_force: int):
    noise = torch.randn(b["action"].shape[0], policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(0)).to(b["action"].device)
    policy.reset()
    pred = policy.predict_action_chunk({k: v for k, v in b.items() if k != "action"}, noise=noise)
    tgt = b["action"][..., :7]
    out = {"action_mse": float(((pred[..., :7] - tgt) ** 2).mean())}
    if n_force:
        out["force_mse"] = float(((pred[..., 7] - b["force_target"]) ** 2).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    ck = Path(a.ckpt)
    meta = json.loads((ck / "train_meta.json").read_text())
    tuned = TouchVLAPolicy.from_pretrained(ck).to(a.device).eval()
    tuned.config.device = a.device
    cfg = tuned.config
    base, _ = make_policy(meta["arm"], chunk=cfg.chunk_size, n_action_steps=cfg.n_action_steps, device=a.device)
    base.eval()
    eps = success_episodes(a.data)[: meta["episodes"] or None]
    probe = LeRobotDataset("local/x", root=a.data, video_backend="pyav")
    ds = LeRobotDataset("local/x", root=a.data, episodes=eps, video_backend="pyav",
                        delta_timestamps=delta_timestamps(cfg, probe.fps))
    raw = next(iter(torch.utils.data.DataLoader(ds, batch_size=a.n, shuffle=True,
                                                generator=torch.Generator().manual_seed(0))))
    b = train_batch(raw, cfg, Norm.load(ck / "norm.json"), AutoTokenizer.from_pretrained(cfg.vlm_model_name), a.device)
    n_force = 1 if cfg.outputs_force else 0
    res = {"pretrained_untuned": errors(base, b, n_force), "fine_tuned": errors(tuned, b, n_force)}
    print(json.dumps(res, indent=1))
    (ck / "overfit_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
