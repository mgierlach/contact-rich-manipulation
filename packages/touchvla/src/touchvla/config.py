"""TouchVLA configuration: SmolVLA plus switches for the five ablation arms.

| arm          | tactile_mode     | force_out | tactile at test time | force output             |
|--------------|------------------|-----------|----------------------|--------------------------|
| V            | none             | none      | no                   | none (open-loop torque)  |
| V+T_in       | prefix | expert  | none      | yes                  | none                     |
| V+F_out      | none             | flow      | no                   | force chunk (flow head)  |
| V+T_in+F_out | prefix | expert  | flow      | yes                  | force chunk (flow head)  |
| V+F_hat      | none             | aux       | no                   | force chunk (aux head)   |

tactile_mode
  prefix  K tactile tokens (MLP over a tactile history window) appended to the VLM prefix after the state token
  expert  one tactile embedding added to every action-expert token through a zero-initialised tanh gate
force_out
  flow    the future grip-force chunk is an extra action channel, generated jointly by flow matching (data-only change)
  aux     "imagined force": a regression head on the action expert's features predicts the force chunk from vision;
          trained with an auxiliary loss, no tactile input at any time
"""
from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

TACTILE_DIM = 74            # 72 taxels + 2 pad normal forces, as in tacdata
ARMS = {
    "V": dict(tactile_mode="none", force_out="none"),
    "V+T_in": dict(tactile_mode="prefix", force_out="none"),
    "V+T_in(expert)": dict(tactile_mode="expert", force_out="none"),
    "V+F_out": dict(tactile_mode="none", force_out="flow"),
    "V+T_in+F_out": dict(tactile_mode="prefix", force_out="flow"),
    "V+F_hat": dict(tactile_mode="none", force_out="aux"),
}


@PreTrainedConfig.register_subclass("touchvla")
@dataclass
class TouchVLAConfig(SmolVLAConfig):
    tactile_mode: str = "none"          # none | prefix | expert
    force_out: str = "none"             # none | flow | aux
    n_tactile_tokens: int = 4           # K in {1, 4, 12}
    tactile_history: int = 8            # frames of tactile history fed to the encoder
    tactile_dim: int = TACTILE_DIM
    tactile_hidden: int = 256
    force_loss_weight: float = 0.1      # aux head only
    base_action_dim: int = 7            # robot action without the force channel

    def __post_init__(self):
        super().__post_init__()
        assert self.tactile_mode in ("none", "prefix", "expert"), self.tactile_mode
        assert self.force_out in ("none", "flow", "aux"), self.force_out
        if self.tactile_mode == "prefix":
            assert self.prefix_length <= 0, "tactile prefix tokens are appended after the state token: no prefix padding"

    @property
    def uses_touch(self) -> bool:
        return self.tactile_mode != "none"

    @property
    def outputs_force(self) -> bool:
        return self.force_out != "none"


def arm_config(arm: str, **kw) -> TouchVLAConfig:
    return TouchVLAConfig(**ARMS[arm], **kw)
