import numpy as np
from tacsim.ik import IK
from tacsim.scene import build_model


def test_ik_reaches_workspace_top_down():
    m = build_model()
    ik = IK(m)
    rng = np.random.default_rng(0)
    q = np.array([0.0, -0.5, 0.5, 1.2, 0.0])
    errs, downs = [], []
    for _ in range(40):
        pos = np.array([rng.uniform(0.16, 0.26), rng.uniform(-0.12, 0.12), rng.uniform(0.02, 0.06)])
        q, err = ik.solve_best(pos, rng.uniform(-0.6, 0.6) + np.arctan2(pos[1], pos[0]), q)
        _, R = ik.fk(q)
        errs.append(err); downs.append(-R[2, 0])
    assert np.median(errs) < 2e-3 and np.max(errs) < 8e-3
    assert np.min(downs) > 0.97   # approach axis within ~14 deg of vertical
