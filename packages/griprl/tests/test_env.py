import numpy as np
from griprl.env import GripForceEnv


def test_obs_dims_and_episode_ends():
    for tac, n in ((False, 3 + 4 + 4), (True, 3 + 4 + 4 + 12)):
        e = GripForceEnv(tactile=tac)
        o, _ = e.reset(seed=0)
        assert o.shape == (n,)
        done, steps = False, 0
        while not done:
            o, _r, done, _, info = e.step(np.zeros(1))
            steps += 1
        assert info["outcome"] in {"success", "crushed", "dropped", "timeout", "not_grasped", "sim_error"}
        assert 10 < steps < 400
