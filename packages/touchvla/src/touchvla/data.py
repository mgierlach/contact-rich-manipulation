"""tacdata (LeRobot v3) -> TouchVLA training batches, and live tacsim observations -> inference batches.

Normalisation (own, saved with the checkpoint): state/action/tactile mean-std from the dataset stats; the grip force
(max over the two pads, the quantity tacsim's crush model and the expert's force loop use) is standardised with stats
computed from the parquet column (no video decoding).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import TouchVLAConfig
from .modeling import FORCE_TARGET, TACTILE_HIST

CAMS = ("front", "wrist")
TOK, MASK = "observation.language.tokens", "observation.language.attention_mask"


GRIP, GRIP_EPS = 6, 1e-3   # gripper action channel: 1.0 = open, ~0.02-0.1 = closing torque


class Norm:
    def __init__(self, stats: dict):
        self.s = {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in stats.items()}

    @classmethod
    def from_dataset(cls, ds) -> Norm:
        st = ds.meta.stats
        pick = lambda k: {"mean": np.asarray(st[k]["mean"]).reshape(-1), "std": np.asarray(st[k]["std"]).reshape(-1)}
        tac = {m: np.concatenate([pick("observation.tactile")[m], pick("observation.grip_force")[m]])
               for m in ("mean", "std")}
        hf = ds.hf_dataset.with_format("numpy")
        gf = np.stack(hf["observation.grip_force"]).max(-1)
        act = pick("action")
        # gripper channel in log space (same fix as touchpolicy ACT: raw mean/std makes a 2x torque error ~0.1 sigma)
        g = np.log(np.clip(np.stack(hf["action"])[:, GRIP], GRIP_EPS, None))
        act["mean"][GRIP], act["std"][GRIP] = g.mean(), g.std()
        return cls({"state": pick("observation.state"), "action": act, "tactile": tac,
                    "force": {"mean": np.array([gf.mean()]), "std": np.array([gf.std()])},
                    "grip_log": {"on": np.array([1.0])}})

    def save(self, path: Path):
        Path(path).write_text(json.dumps({k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in self.s.items()}))

    @classmethod
    def load(cls, path: Path) -> Norm:
        return cls(json.loads(Path(path).read_text()))

    def _log_grip(self, key) -> bool:
        return key == "action" and "grip_log" in self.s

    def n(self, key, x):
        m, s = (torch.as_tensor(self.s[key][k], dtype=x.dtype, device=x.device) for k in ("mean", "std"))
        if self._log_grip(key):
            x = x.clone()
            x[..., GRIP] = torch.log(x[..., GRIP].clamp_min(GRIP_EPS))
        return (x - m) / (s + 1e-6)

    def un(self, key, x):
        m, s = (torch.as_tensor(self.s[key][k], dtype=x.dtype, device=x.device) for k in ("mean", "std"))
        y = x * (s + 1e-6) + m
        if self._log_grip(key):
            y = y.clone()
            y[..., GRIP] = torch.exp(y[..., GRIP])
        return y


def delta_timestamps(cfg: TouchVLAConfig, fps: int) -> dict:
    h = cfg.tactile_history
    return {
        "action": [k / fps for k in range(cfg.chunk_size)],
        "observation.tactile": [(i - h + 1) / fps for i in range(h)],
        # history (oldest..now) followed by the force after each action of the chunk
        "observation.grip_force": [i / fps for i in range(-h + 1, cfg.chunk_size + 1)],
    }


def tokenize(tokenizer, tasks: list[str], cfg: TouchVLAConfig) -> tuple[torch.Tensor, torch.Tensor]:
    t = tokenizer([x if x.endswith("\n") else x + "\n" for x in tasks], padding="max_length", padding_side="right",
                  max_length=cfg.tokenizer_max_length, truncation=True, return_tensors="pt")
    return t["input_ids"], t["attention_mask"].bool()


def train_batch(raw: dict, cfg: TouchVLAConfig, norm: Norm, tokenizer, device) -> dict:
    """raw = a collated LeRobotDataset batch fetched with `delta_timestamps(cfg, fps)`."""
    h = cfg.tactile_history
    b = {f"observation.images.{c}": raw[f"observation.images.{c}"].to(device) for c in CAMS}
    b["observation.state"] = norm.n("state", raw["observation.state"].float()).to(device)
    act = norm.n("action", raw["action"].float())
    gf = raw["observation.grip_force"].float()                               # (B, h + chunk, 2)
    force = norm.n("force", gf[:, h:].amax(-1, keepdim=True))               # (B, chunk, 1), max over pads
    if cfg.force_out == "flow":
        act = torch.cat([act, force], -1)
    b["action"] = act.to(device)
    pad = raw["action_is_pad"].to(device)
    b["action_is_pad"] = pad
    b["actions_id_pad"] = pad        # sic: the key SmolVLAPolicy.forward actually reads in lerobot 0.4.4
    b[FORCE_TARGET] = force.squeeze(-1).to(device)
    if cfg.uses_touch:
        tac = torch.cat([raw["observation.tactile"].float(), gf[:, :h]], -1)  # (B, h, 74)
        b[TACTILE_HIST] = norm.n("tactile", tac).to(device)
    b[TOK], b[MASK] = (x.to(device) for x in tokenize(tokenizer, list(raw["task"]), cfg))
    return b


def success_episodes(root: str | Path) -> list[int]:
    m = pd.read_parquet(Path(root) / "meta" / "tacsim_episodes.parquet")
    return m.loc[m.outcome == "success", "episode_index"].astype(int).tolist()


class LiveObs:
    """Builds single-step inference batches from tacsim observations, keeping the tactile history."""

    def __init__(self, cfg: TouchVLAConfig, norm: Norm, tokenizer, device, task: str):
        self.cfg, self.norm, self.device = cfg, norm, device
        self.tok, self.mask = (x.to(device) for x in tokenize(tokenizer, [task], cfg))
        self.hist = deque(maxlen=cfg.tactile_history)

    def __call__(self, obs: dict) -> dict:
        tac = obs["tactile"]
        frame = np.concatenate([tac.reshape(-1), tac[:, 0].sum(axis=(1, 2))]).astype(np.float32)
        if not self.hist:
            self.hist.extend([frame] * self.cfg.tactile_history)   # pad the start like LeRobot (repeat first frame)
        else:
            self.hist.append(frame)
        b = {f"observation.images.{c}": torch.from_numpy(obs[f"image_{c}"]).permute(2, 0, 1).float().div(255)
             .unsqueeze(0).to(self.device) for c in CAMS}
        b["observation.state"] = self.norm.n("state", torch.from_numpy(obs["state"]).float()).unsqueeze(0).to(self.device)
        b[TOK], b[MASK] = self.tok, self.mask
        if self.cfg.uses_touch:
            b[TACTILE_HIST] = self.norm.n("tactile", torch.from_numpy(np.stack(self.hist))).unsqueeze(0).to(self.device)
        return b
