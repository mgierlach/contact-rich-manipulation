"""Pressing a 1 N ball onto each taxel geom must light exactly that taxel with ~1 N."""
from pathlib import Path

import mujoco
import numpy as np
import pytest
from tacsim.tactile import read_pads

ASSETS = Path(__file__).parents[1] / "src" / "tacsim" / "assets" / "so101"
SCENE = """<mujoco><include file="so101_tactile.xml"/><option timestep="0.002" gravity="0 0 0"/>
<worldbody><body name="ball" pos="0.3 0 0.3"><freejoint/>
<geom name="ball" type="sphere" size="0.0015" mass="0.02" contype="2" conaffinity="2"/></body></worldbody></mujoco>"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    p = ASSETS / "_test_scene.xml"
    p.write_text(SCENE)
    try:
        m = mujoco.MjModel.from_xml_path(str(p))
    finally:
        p.unlink()
    b = m.body("ball")
    m.dof_damping[b.dofadr[0]: b.dofadr[0] + 6] = 0.5
    return m


@pytest.mark.parametrize("pad,sign,i,j", [(p, s, i, j) for p, s in (("fixed", 1), ("moving", -1)) for i in (0, 2) for j in (0, 3)])
def test_taxel_mapping(model, pad, sign, i, j):
    m = model
    d = mujoco.MjData(m)
    d.qpos[m.joint("gripper").qposadr[0]] = 1.2
    mujoco.mj_forward(m, d)
    for a in range(m.nu):
        d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    g = m.geom(f"{pad}_t{i}{j}").id
    n = d.xmat[m.body(f"pad_{pad}").id].reshape(3, 3)[:, 0] * sign
    bj = m.jnt_qposadr[m.body("ball").jntadr[0]]
    bid = m.body("ball").id
    d.qpos[bj:bj + 3] = d.geom_xpos[g] + n * 0.0041
    mujoco.mj_forward(m, d)
    for k in range(300):
        d.xfrc_applied[bid, :3] = -n * min(1.0, k / 150)
        mujoco.mj_step(m, d)
    tac = read_pads(m, d)[0 if pad == "fixed" else 1, 0]   # normal channel (4 along, 3 across)
    assert tac[j, i] == pytest.approx(1.0, abs=0.05)
    assert (np.abs(tac) > 1e-3).sum() == 1
