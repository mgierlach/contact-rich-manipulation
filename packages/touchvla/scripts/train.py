"""Fine-tune a TouchVLA arm on a tacdata dataset (local MPS pilot / overfit test, or the full run on a cloud GPU).

usage:
  overfit:  python scripts/train.py --data ../../data/tacsim-fragile-expert --arm V+T_in+F_out --episodes 3 --steps 300 --out runs/overfit
  pilot:    python scripts/train.py --data ../../data/tacsim-fragile-expert --arm V --steps 1000 --out runs/pilot_V
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from touchvla.build import make_policy
from touchvla.data import Norm, delta_timestamps, success_episodes, train_batch
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=0, help="use only the first N successful episodes (overfit test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pretrained", default="lerobot/smolvla_base")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=10)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    policy, rep = make_policy(a.arm, chunk=a.chunk, n_action_steps=a.n_action_steps,
                              pretrained=a.pretrained or None, device=a.device)
    cfg = policy.config
    eps = success_episodes(a.data)
    if a.episodes:
        eps = eps[: a.episodes]
    probe = LeRobotDataset("local/x", root=a.data, video_backend="pyav")
    ds = LeRobotDataset("local/x", root=a.data, episodes=eps, video_backend="pyav",
                        delta_timestamps=delta_timestamps(cfg, probe.fps))
    norm = Norm.from_dataset(probe); norm.save(out / "norm.json")
    tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    params = policy.get_optim_params()
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) *
                                              (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.975 + 0.025))
    meta = dict(vars(a), n_episodes=len(eps), n_frames=len(ds), trainable_m=sum(p.numel() for p in params) / 1e6,
                missing_new_modules=rep["missing"])
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("arm", "n_episodes", "n_frames", "trainable_m")}), flush=True)

    policy.train()
    log, step, t0, it = [], 0, time.time(), iter(dl)
    while step < a.steps:
        try:
            raw = next(it)
        except StopIteration:
            it = iter(dl); raw = next(it)
        t_data = time.time()
        b = train_batch(raw, cfg, norm, tok, a.device)
        loss, ld = policy.forward(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step(); sched.step(); step += 1
        if a.device == "mps":
            torch.mps.synchronize()
        if step % a.log_every == 0 or step == 1:
            rec = dict(step=step, loss=float(loss), grad_norm=float(gn), lr=sched.get_last_lr()[0],
                       force_loss=ld.get("force_loss"), samples_per_s=a.batch * step / (time.time() - t0),
                       step_ms=1000 * (time.time() - t_data),
                       mps_gb=torch.mps.current_allocated_memory() / 1e9 if a.device == "mps" else None)
            if cfg.tactile_mode == "expert":
                rec["gate"] = float(torch.tanh(policy.model.tactile_gate))
            log.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            (out / "train_log.json").write_text(json.dumps(log))
    policy.save_pretrained(out)
    print(f"saved {out} after {step} steps in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
