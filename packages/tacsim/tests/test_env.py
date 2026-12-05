import numpy as np
from tacsim.env import TacSimEnv
from tacsim.expert import ScriptedExpert


def test_privileged_expert_places_box():
    env = TacSimEnv()
    env.reset(seed=1, options={"category": "box", "grip_gain": 1.0})
    _, info = ScriptedExpert(env, "privileged").rollout(record=False)
    assert info["outcome"] == "success"
    assert info["peak_grip"] < info["instance"]["crush"]


def test_grip_gain_scales_open_loop_force():
    forces = []
    for g in (0.7, 1.3):
        env = TacSimEnv()
        env.reset(seed=2, options={"category": "box", "grip_gain": g})
        ex = ScriptedExpert(env, "vision_only")
        ex.rollout(record=False)
        f = np.array([a for a, c in ex.force_trace if not np.isnan(c)])
        forces.append(np.median(f[20:]))
    assert 1.5 < forces[1] / forces[0] < 2.2       # ~1.3/0.7


def test_outcome_labels_exclusive():
    env = TacSimEnv()
    env.reset(seed=3)
    _, info = ScriptedExpert(env, "vision_only").rollout(record=False)
    assert info["outcome"] in {"success", "crushed", "dropped", "timeout", "not_grasped", "sim_error"}
