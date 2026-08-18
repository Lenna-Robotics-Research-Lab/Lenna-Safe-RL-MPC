import unittest

import numpy as np

from safe_rl_mpc.config import MPCConfig, RobotConfig
from safe_rl_mpc.controllers.mpc import NonlinearMPC
from safe_rl_mpc.envs.navigation import Obstacle


class MPCTests(unittest.TestCase):
    def test_scipy_fallback_returns_bounded_control(self):
        robot = RobotConfig()
        config = MPCConfig(horizon=10, backend="scipy", max_iterations=35)
        controller = NonlinearMPC(robot, config, [Obstacle(4.0, 4.0, 0.2)])
        result = controller.solve(np.zeros(5), np.array([1.0, 0.0]))
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.predicted_states.shape, (11, 5))
        self.assertGreaterEqual(result.control[0], robot.acceleration_min)
        self.assertLessEqual(result.control[0], robot.acceleration_max)


if __name__ == "__main__":
    unittest.main()
