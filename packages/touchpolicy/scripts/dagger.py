"""DAgger for the grip-force channel of ACT, with the privileged expert's force loop as the corrector.

Why: behaviour cloning copied the expert's grip *command*, not the feedback loop that produced it (A2). The policy
never visits states where it squeezes too hard, so it never sees the correction. DAgger rolls out the policy, asks
the expert what it would command in the states the policy actually reaches, and retrains on the union.

The scripted expert is a phase planner and can't take over the arm mid-episode, but its force loop is a function of
the current state, so the gripper channel can be relabelled anywhere:
  - gripper commanded open           -> 1.0 (the expert's torque fraction outside force phases)
  - closing, before the grasp holds  -> torque for the expert's ramped goal force (40% of target at first contact,
                                        100% after 20 steps), as the expert commands it
  - closing, grasp established       -> the torque that brings the measured pad force to the goal:
                                        previous command × goal / measured, clipped to ×[0.5, 2]
The goal force is the privileged one (true f_min and crush threshold). Arm channels of DAgger frames are masked out
of the loss: only the grip channel is corrected; the arm still learns from the original expert demos.

usage:
  python scripts/dagger.py collect --ckpt ../../runs/act_vision_touch_s0 --out ../../data/dagger_vt/iter1 --n 150 --seed0 60000
  python scripts/dagger.py train --base ../../runs/act_vision_touch_s0 --init ../../runs/act_vision_touch_s0 \
      --expert ../../data/tacsim-fragile-expert --dagger ../../data/dagger_vt/iter1 --steps 5000 --out ../../runs/dagger_vt_it1
"""
import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES
from tacdata.export import FPS, features, task_text
from tacsim.env import TacSimEnv
from tacsim.expert import RAMP_STEPS, ScriptedExpert, torque_for_force
from touchpolicy.common import ENV, GRIP, add_env_state, device, grip_from_log, grip_to_log, success_episodes

sys.path.insert(0, str(Path(__file__).parent))
from eval_act import obs_to_batch

CLOSING = 0.1          # gripper position target below this = commanding closed (CLOSED = -0.17, open >= 0.3)
K_NOMINAL = 16.0       # the expert's nominal force/torque calibration (N per Nm)


def load_policy(ck: Path, ensemble: float | None):
    meta = json.loads((ck / "train_meta.json").read_text())
    policy = ACTPolicy.from_pretrained(ck).to(device()).eval()
    if ensemble is not None:
        policy.config.temporal_ensemble_coeff, policy.config.n_action_steps = ensemble, 1
        policy.temporal_ensembler = ACTTemporalEnsembler(ensemble, policy.config.chunk_size)
    with open(ck / "stats.pkl", "rb") as f:
        stats = pickle.load(f)
    pre, post = make_act_pre_post_processors(policy.config, dataset_stats=stats)
    return policy, pre, post, meta


class GripCorrector:
    """The privileged expert's force loop, evaluated in whatever state the policy reaches."""

    def __init__(self, env: TacSimEnv):
        self.f_target = ScriptedExpert(env, "privileged").target_force()
        self.contact_k = None

    def label(self, obs: dict, act: np.ndarray, prev_tau: float | None) -> float:
        if act[5] >= CLOSING:
            self.contact_k = None
            return 1.0
        f_meas = float(obs["tactile"][:, 0].sum(axis=(1, 2)).max())
        if self.contact_k is None and f_meas > 0.1:
            self.contact_k = 0
        if self.contact_k is not None:
            self.contact_k += 1
            f_goal = self.f_target * min(1.0, 0.4 + 0.6 * self.contact_k / RAMP_STEPS)
        else:
            f_goal = 0.4 * self.f_target
        if prev_tau is not None and f_meas > 0.3 * f_goal:
            return float(np.clip(prev_tau * np.clip(f_goal / f_meas, 0.5, 2.0), 0.02, 1.0))
        return torque_for_force(f_goal, K_NOMINAL)


def collect(a):
    ck = Path(a.ckpt)
    policy, pre, post, meta = load_policy(ck, a.ensemble)
    touch = ENV in policy.config.input_features
    cams, size = tuple(meta["cameras"]), meta["image_size"]
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)                  # a half-written dataset from an interrupted run
    ds = LeRobotDataset.create(repo_id=f"local/{out.parent.name}_{out.name}", fps=FPS, features=features(cams, size),
                               root=out, robot_type="so101_tactile_sim", use_videos=True, vcodec="h264")
    env = TacSimEnv(cameras=cams, image_size=size, split=a.split)
    rows, t0 = [], time.time()
    try:
        for i in range(a.n):
            seed = a.seed0 + i
            obs, info = env.reset(seed=seed)
            policy.reset()
            corr, prev_tau, done, n_changed = GripCorrector(env), None, False, 0
            task = task_text(env.inst.category)
            while not done:
                with torch.no_grad():
                    act = post(policy.select_action(pre(obs_to_batch(obs, cams, touch))))
                    if meta.get("grip_log"):
                        act = grip_from_log(act)
                act = act.squeeze(0).cpu().numpy().astype(np.float32)
                lab = act.copy()
                lab[GRIP] = corr.label(obs, act, prev_tau)
                n_changed += int(abs(np.log(max(lab[GRIP], 1e-3)) - np.log(max(act[GRIP], 1e-3))) > 0.1)
                tac = obs["tactile"]
                frame = {"observation.state": obs["state"], "observation.tactile": tac.reshape(-1).astype(np.float32),
                         "observation.grip_force": tac[:, 0].sum(axis=(1, 2)).astype(np.float32),
                         "action": lab, "phase": np.array([0, 0], dtype=np.int64), "task": task}
                for c in cams:
                    frame[f"observation.images.{c}"] = obs[f"image_{c}"]
                ds.add_frame(frame)
                obs, _, term, trunc, info = env.step(act)          # the POLICY acts; the expert only labels
                prev_tau = float(act[GRIP])
                done = term or trunc
            ds.save_episode()
            inst = info["instance"]
            rows.append(dict(episode_index=i, seed=seed, mode="dagger", split=a.split, outcome=info["outcome"],
                             n_frames=info["steps"], peak_grip=info["peak_grip"], max_slip=info["max_slip"],
                             grip_gain=info["grip_gain"], f_target=corr.f_target, frac_relabelled=n_changed / info["steps"],
                             policy=ck.name, **{f"inst_{k}": v for k, v in inst.items()}))
            if (i + 1) % 25 == 0:
                d = pd.DataFrame(rows)
                print(f"{out}: {i + 1}/{a.n} in {time.time() - t0:.0f}s; outcomes {d.outcome.value_counts().to_dict()}; "
                      f"grip relabelled on {d.frac_relabelled.mean():.0%} of frames", flush=True)
    finally:
        ds.finalize()
        pd.DataFrame(rows).to_parquet(out / "meta" / "tacsim_episodes.parquet", index=False)
    (out / "DONE").write_text(json.dumps(dict(n=len(rows), seconds=round(time.time() - t0))))


class Tagged(torch.utils.data.Dataset):
    def __init__(self, ds, flag: bool):
        self.ds, self.flag = ds, flag

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        item["is_dagger"] = torch.tensor(self.flag)
        return item


def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    base, init, out = Path(a.base), Path(a.init), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((base / "train_meta.json").read_text())
    with open(base / "stats.pkl", "rb") as f:
        stats_t = pickle.load(f)           # keep the base normalisation fixed across DAgger iterations
    policy = ACTPolicy.from_pretrained(init).to(device()).train()
    cfg = policy.config
    pre, _ = make_act_pre_post_processors(cfg, dataset_stats=stats_t)
    touch = ENV in cfg.input_features
    dt = {"action": [k / FPS for k in range(cfg.chunk_size)]}
    exp = LeRobotDataset(f"local/{Path(a.expert).name}", root=a.expert, episodes=success_episodes(a.expert),
                         video_backend="pyav", delta_timestamps=dt)
    dag = [LeRobotDataset(f"local/{Path(p).parent.name}_{Path(p).name}", root=p, video_backend="pyav",
                          delta_timestamps=dt) for p in a.dagger]
    parts = [Tagged(exp, False)] + [Tagged(d, True) for d in dag]
    cat = torch.utils.data.ConcatDataset(parts)
    n_exp, n_dag = len(exp), sum(len(d) for d in dag)
    w = np.r_[np.full(n_exp, (1 - a.dagger_share) / n_exp), np.full(n_dag, a.dagger_share / n_dag)]
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=a.steps * a.batch,
                                                     replacement=True)
    dl = torch.utils.data.DataLoader(cat, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad],
         "lr": cfg.optimizer_lr_backbone},
    ], lr=a.lr, weight_decay=cfg.optimizer_weight_decay)
    m = dict(meta, out=str(out), init=str(init), base=str(base), dagger=a.dagger, steps=a.steps, lr=a.lr,
             dagger_share=a.dagger_share, n_expert_frames=n_exp, n_dagger_frames=n_dag, seed=a.seed)
    (out / "train_meta.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m), flush=True)
    t0, log = time.time(), []
    for step, batch in enumerate(dl, 1):
        is_dag = batch.pop("is_dagger").to(device())
        if touch:
            batch = add_env_state(batch)
        batch["action"] = grip_to_log(batch["action"])
        batch = pre(batch)
        b = dict(batch)
        b[OBS_IMAGES] = [b[k] for k in cfg.image_features]
        actions_hat, (mu, log_sigma_x2) = policy.model(b)
        wch = torch.ones(len(is_dag), 1, actions_hat.shape[-1], device=actions_hat.device)
        wch[is_dag.bool(), :, :GRIP] = 0.0              # DAgger frames: grip channel only
        mask = (~b["action_is_pad"]).unsqueeze(-1) * wch
        l1 = (F.l1_loss(b["action"], actions_hat, reduction="none") * mask).sum() / mask.sum().clamp_min(1)
        kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
        loss = l1 + cfg.kl_weight * kld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        if step % 200 == 0 or step == 1:
            g = (F.l1_loss(b["action"][..., GRIP], actions_hat[..., GRIP], reduction="none") * mask[..., GRIP])
            row = dict(step=step, loss=loss.item(), l1=l1.item(), kld=kld.item(),
                       grip_l1_dagger=float(g[is_dag.bool()].sum() / mask[is_dag.bool()][..., GRIP].sum().clamp_min(1)),
                       sec=round(time.time() - t0))
            log.append(row); print(json.dumps(row), flush=True)
        if step >= a.steps:
            break
    policy.save_pretrained(out)
    shutil.copy(base / "stats.pkl", out / "stats.pkl")
    (out / "train_log.json").write_text(json.dumps(log))
    print(f"saved {out} after {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ckpt", required=True); c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=150); c.add_argument("--seed0", type=int, default=60_000)
    c.add_argument("--split", default="fragile"); c.add_argument("--ensemble", type=float, default=0.01)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True, help="the BC checkpoint: normalisation stats and metadata")
    t.add_argument("--init", required=True, help="checkpoint to fine-tune from (previous DAgger iteration)")
    t.add_argument("--expert", required=True); t.add_argument("--dagger", nargs="+", required=True)
    t.add_argument("--out", required=True); t.add_argument("--steps", type=int, default=5000)
    t.add_argument("--batch", type=int, default=32); t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--dagger_share", type=float, default=0.5, help="share of each batch drawn from DAgger frames")
    t.add_argument("--workers", type=int, default=6); t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else train(a)


if __name__ == "__main__":
    main()
