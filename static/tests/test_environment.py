import unittest

import numpy as np

from safe_rl_mpc.config import EnvironmentConfig, RobotConfig
from safe_rl_mpc.envs.navigation import DifferentialDriveEnv


class EnvironmentTests(unittest.TestCase):
    def test_reset_and_step_api(self):
        env = DifferentialDriveEnv(RobotConfig(), EnvironmentConfig())
        observation, info = env.reset(seed=4)
        self.assertEqual(observation.shape, (env.observation_size,))
        next_observation, reward, terminated, truncated, info = env.step([0.5, 0.0])
        self.assertEqual(next_observation.shape, observation.shape)
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(bool(info["collision"]))

    def test_collision_detection(self):
        config = EnvironmentConfig(obstacles=[(0.0, 0.0, 0.2)])
        env = DifferentialDriveEnv(RobotConfig(radius=0.25), config)
        env.reset()
        self.assertTrue(env.in_collision())


if __name__ == "__main__":
    unittest.main()
