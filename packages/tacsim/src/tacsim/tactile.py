"""Read the two 3x4 tactile pads.

Sensor layout (verified by tests/test_tactile.py): touch_grid data is channel-major, 3 channels
(normal, shear-1 across, shear-2 along) x 12 taxels, flat taxel index = along * 3 + across.
Normal forces are positive when pressed, in newtons.
"""
from __future__ import annotations

import mujoco
import numpy as np

PADS = ("fixed", "moving")
N_ACROSS, N_ALONG, N_CH = 3, 4, 3


def read_pads(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """(2 pads, 3 channels, 4 along, 3 across) array of forces in N."""
    out = np.empty((2, N_CH, N_ALONG, N_ACROSS))
    for p, name in enumerate(PADS):
        out[p] = d.sensor(f"touch_{name}").data.reshape(N_CH, N_ALONG, N_ACROSS)
    return out


def grip_force(tac: np.ndarray) -> float:
    """Grip force estimate = mean over the two pads of the summed normal force."""
    return float(tac[:, 0].sum(axis=(1, 2)).mean())


def shear_magnitude(tac: np.ndarray) -> float:
    return float(np.linalg.norm(tac[:, 1:].sum(axis=(2, 3)), axis=1).max())
