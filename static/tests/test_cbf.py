import unittest

import numpy as np

from safe_rl_mpc.config import CBFConfig, RobotConfig
from safe_rl_mpc.controllers.cbf import CBFSafetyFilter
from safe_rl_mpc.dynamics import rk4_step
from safe_rl_mpc.envs.navigation import Obstacle


class CBFTests(unittest.TestCase):
    def setUp(self):
        self.robot = RobotConfig(dt=0.1)
        self.filter = CBFSafetyFilter(self.robot, CBFConfig(backend="scipy"))
        self.obstacle = Obstacle(1.0, 0.0, 0.30)

    def test_filter_brakes_for_obstacle_ahead(self):
        state = np.array([0.0, 0.0, 0.0, 0.8, 0.0])
        result = self.filter.filter(state, [1.0, 0.0], [self.obstacle])
        self.assertTrue(result.success)
        self.assertTrue(result.intervened)
        self.assertLess(result.control[0], -2.0)
        self.assertGreaterEqual(float(np.min(result.constraint_residuals)), -1.0e-6)

    def test_closed_loop_preserves_collision_clearance(self):
        obstacle = Obstacle(1.7, 0.0, 0.30)
        state = np.zeros(5)
        minimum_h = float("inf")
        for _ in range(45):
            result = self.filter.filter(state, [1.0, 0.0], [obstacle])
            state = rk4_step(state, result.control, self.robot.dt, self.robot)
            h = self.filter.barrier_values(state, [obstacle])[0]
            minimum_h = min(minimum_h, h)
        self.assertGreaterEqual(minimum_h, -2.0e-3)
        collision_clearance = np.linalg.norm(state[:2] - obstacle.center) - self.robot.radius - obstacle.radius
        self.assertGreater(collision_clearance, 0.0)


if __name__ == "__main__":
    unittest.main()
