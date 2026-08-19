import numpy as np

from safe_rl_mpc.config import SystemConfig
from safe_rl_mpc.envs.dynamic_navigation import DynamicNavigationEnv


def build_env(seed=11):
    config = SystemConfig()
    config.dynamic_obstacles.count = 3
    config.dynamic_obstacles.sensing_noise_position = 0.0
    config.dynamic_obstacles.sensing_noise_velocity = 0.0
    return DynamicNavigationEnv(
        config.robot,
        config.environment,
        config.dynamic_obstacles,
        config.cbf.safety_margin,
        seed,
    )


def test_dynamic_agents_move_and_observation_shape_is_fixed():
    env = build_env()
    observation, _ = env.reset(seed=22, randomize=False)
    before = np.asarray([item.position.copy() for item in env.dynamic_obstacles])
    next_observation, _, _, _, _ = env.step([0.0, 0.0])
    after = np.asarray([item.position for item in env.dynamic_obstacles])
    assert observation.shape == (env.observation_size,)
    assert next_observation.shape == observation.shape
    assert np.any(np.linalg.norm(after - before, axis=1) > 1.0e-5)


def test_seed_reconstructs_identical_crowd():
    first, second = build_env(), build_env()
    first.reset(seed=123, randomize=True)
    second.reset(seed=123, randomize=True)
    assert np.allclose(first.state, second.state)
    assert np.allclose(first._obstacle_positions(), second._obstacle_positions())
    assert np.allclose(
        [item.velocity for item in first.dynamic_obstacles],
        [item.velocity for item in second.dynamic_obstacles],
    )
