import unittest

import numpy as np

from safe_rl_mpc.config import RobotConfig
from safe_rl_mpc.dynamics import continuous_dynamics, rk4_step, wrap_angle


class DynamicsTests(unittest.TestCase):
    def test_continuous_model(self):
        derivative = continuous_dynamics([1.0, 2.0, 0.0, 0.5, 0.2], [1.0, -0.5])
        np.testing.assert_allclose(derivative, [0.5, 0.0, 0.2, 1.0, -0.5])

    def test_rk4_straight_acceleration(self):
        robot = RobotConfig(dt=0.1)
        result = rk4_step(np.zeros(5), np.array([1.0, 0.0]), robot.dt, robot)
        np.testing.assert_allclose(result, [0.005, 0.0, 0.0, 0.1, 0.0], atol=1.0e-10)

    def test_angle_wrap(self):
        self.assertAlmostEqual(float(wrap_angle(3.0 * np.pi)), -np.pi)


if __name__ == "__main__":
    unittest.main()
