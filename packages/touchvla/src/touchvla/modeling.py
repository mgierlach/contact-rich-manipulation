"""TouchVLA = SmolVLA + tactile tokens / gated tactile fusion / force output heads.

Implemented by subclassing (no copy of LeRobot code): the tactile window is stashed on the model before each call and
picked up in the overridden `embed_prefix` / `embed_suffix`; the imagined-force head reads the action expert's
features through a forward hook on `action_out_proj`, so it sees exactly what the action head sees.

Batch keys beyond SmolVLA's:
  observation.tactile_hist  (B, H, 74)  normalised tactile history, oldest first (arms with tactile input)
  force_target              (B, chunk)  normalised future grip force (aux arm; the flow arm carries it in `action`)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
from torch import nn

from .config import TouchVLAConfig

TACTILE_HIST = "observation.tactile_hist"
FORCE_TARGET = "force_target"


class TactileEncoder(nn.Module):
    """MLP over a flattened tactile history window -> K tokens of the target width."""

    def __init__(self, in_dim: int, history: int, k: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.k, self.out_dim = k, out_dim
        self.net = nn.Sequential(nn.Linear(in_dim * history, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, k * out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, H, in_dim) -> (B, K, out_dim)
        return self.net(x.flatten(1)).view(x.shape[0], self.k, self.out_dim)


class TouchVLAFlowMatching(VLAFlowMatching):
    """Adds touch modules to an already constructed VLAFlowMatching (see TouchVLAPolicy.__init__)."""

    def init_touch(self, cfg: TouchVLAConfig):
        h_vlm = self.vlm_with_expert.config.text_config.hidden_size
        h_exp = self.vlm_with_expert.expert_hidden_size
        dev = self.action_out_proj.weight.device
        self._touch = None
        self._expert_feats = None
        if cfg.tactile_mode == "prefix":
            self.tactile_enc = TactileEncoder(cfg.tactile_dim, cfg.tactile_history, cfg.n_tactile_tokens, h_vlm,
                                              cfg.tactile_hidden).to(dev)
        elif cfg.tactile_mode == "expert":
            self.tactile_enc = TactileEncoder(cfg.tactile_dim, cfg.tactile_history, 1, h_exp, cfg.tactile_hidden).to(dev)
            self.tactile_gate = nn.Parameter(torch.zeros(1, device=dev))     # starts as plain SmolVLA
        if cfg.force_out == "aux":
            self.force_head = nn.Sequential(nn.Linear(h_exp, 256), nn.GELU(), nn.Linear(256, 1)).to(dev)
            self.action_out_proj.register_forward_hook(self._capture)

    def _capture(self, _module, inputs, _output):
        self._expert_feats = inputs[0]

    def _touch_tokens(self, dtype):
        if self._touch is None:
            raise ValueError(f"this arm needs '{TACTILE_HIST}' in the batch")
        return self.tactile_enc(self._touch.to(self.action_out_proj.weight.device, torch.float32)).to(dtype)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        embs, pad_masks, att_masks = super().embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        if self.config.tactile_mode != "prefix":
            return embs, pad_masks, att_masks
        tok = self._touch_tokens(embs.dtype)
        b, k = tok.shape[:2]
        ones = torch.ones(b, k, dtype=torch.bool, device=embs.device)
        # att=1 like the state token: images and language never attend to touch; touch attends to everything before
        return torch.cat([embs, tok], 1), torch.cat([pad_masks, ones], 1), torch.cat([att_masks, ones], 1)

    def embed_suffix(self, noisy_actions, timestep):
        embs, pad_masks, att_masks = super().embed_suffix(noisy_actions, timestep)
        if self.config.tactile_mode == "expert":
            embs = embs + torch.tanh(self.tactile_gate).to(embs.dtype) * self._touch_tokens(embs.dtype)
        return embs, pad_masks, att_masks


class TouchVLAPolicy(SmolVLAPolicy):
    config_class = TouchVLAConfig
    name = "touchvla"

    def __init__(self, config: TouchVLAConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.model.__class__ = TouchVLAFlowMatching            # reuse the constructed VLM; no second load
        self.model.init_touch(config)

    def _stash(self, batch):
        self.model._touch = batch.get(TACTILE_HIST) if self.config.uses_touch else None

    def forward(self, batch, noise=None, time=None, reduction: str = "mean"):
        self._stash(batch)
        loss, ld = super().forward(batch, noise=noise, time=time, reduction="none")      # (B,)
        if self.config.force_out == "aux":
            feats = self.model._expert_feats[:, -self.config.chunk_size:]
            pred = self.model.force_head(feats).squeeze(-1)                                 # (B, chunk)
            fl = F.mse_loss(pred, batch[FORCE_TARGET].to(pred.dtype), reduction="none")
            pad = batch.get("action_is_pad")
            if pad is not None:
                fl = fl * (~pad).to(fl.dtype)
            fl = fl.mean(1)
            ld["force_loss"] = fl.mean().item()
            loss = loss + self.config.force_loss_weight * fl
        if reduction == "none":
            return loss, ld
        ld["loss"] = loss.mean().item()
        return loss.mean(), ld

    @torch.no_grad()
    def predict_action_chunk(self, batch, noise=None, **kwargs):
        """Returns (B, chunk, base_action_dim [+ 1 force channel for arms with force output]), normalised."""
        self._stash(batch)
        actions = super().predict_action_chunk(batch, noise=noise, **kwargs)
        if self.config.force_out == "aux":
            f = self.model.force_head(self.model._expert_feats[:, -self.config.chunk_size:])
            actions = torch.cat([actions, f.to(actions.dtype)], dim=-1)
        return actions

    def get_optim_params(self):
        # SmolVLA trains only the expert + projections when train_expert_only; our new modules must train too
        return [p for p in self.parameters() if p.requires_grad]
