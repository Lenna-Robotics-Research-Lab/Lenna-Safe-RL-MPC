import numpy as np

from safe_rl_mpc.config import SystemConfig
from safe_rl_mpc.hierarchy import ABLATION_MODES, HierarchicalNavigationEnv


def test_ablation_switches_are_exact():
    expected = {
        "A": (True, True),
        "B": (True, False),
        "C": (False, True),
        "D": (False, False),
        "E": (True, True),
    }
    assert {key: (mode.use_rl, mode.use_cbf) for key, mode in ABLATION_MODES.items()} == expected


def test_ablation_switch_controls_embedded_hocbf():
    config = SystemConfig()
    safe = HierarchicalNavigationEnv(config, ABLATION_MODES["A"])
    nominal = HierarchicalNavigationEnv(config, ABLATION_MODES["B"])
    assert safe.mpc.use_hocbf is True
    assert nominal.mpc.use_hocbf is False


def test_rl_action_is_body_frame_subgoal_and_pure_mpc_uses_goal():
    config = SystemConfig()
    rl_env = HierarchicalNavigationEnv(config, ABLATION_MODES["A"])
    rl_env.reset(seed=1, randomize=False)
    rl_env.plant.state[2] = np.pi / 2
    subgoal = rl_env.action_to_subgoal([1.0, 0.0])
    assert np.allclose(subgoal, [0.0, config.environment.max_subgoal_distance], atol=1.0e-8)
    mpc_env = HierarchicalNavigationEnv(config, ABLATION_MODES["C"])
    mpc_env.reset(seed=1, randomize=False)
    assert np.allclose(mpc_env.action_to_subgoal([0.0, 0.0]), config.environment.goal)
