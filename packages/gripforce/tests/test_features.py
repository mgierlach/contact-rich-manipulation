import numpy as np
from gripforce.controller import online_features
from gripforce.features import snapshot


def test_snapshot_sums_and_centroid():
    tac = np.zeros((2, 3, 4, 3), dtype=np.float32)
    tac[0, 0, 3, :] = 1.0          # fixed pad: load on the tip row
    tac[1, 2, 1, 1] = 0.5          # moving pad: along-shear
    f = snapshot(tac, np.arange(7, dtype=np.float32), "x")
    assert f["x_normal_0"] == 3.0 and f["x_centroid_along_0"] == 3.0
    assert f["x_shear_along_1"] == 0.5 and f["x_jaw"] == 5.0 and f["x_torque"] == 6.0


def test_online_features_load_delta():
    z = np.zeros((2, 3, 4, 3), dtype=np.float32)
    lifted = z.copy(); lifted[:, 2, 0, 0] = 0.4; lifted[:, 0, 0, 0] = 2.0
    obs = lambda t: {"tactile": t, "state": np.zeros(7, dtype=np.float32)}
    row = online_features("egg_carton", obs(z), [obs(lifted)] * 10)
    assert row["cat_egg_carton"] == 1.0 and abs(row["dshear_along_sum"] - 0.8) < 1e-6
    assert abs(row["friction_use"] - 0.2) < 1e-6
