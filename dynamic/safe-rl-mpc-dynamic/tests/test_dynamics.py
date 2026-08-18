import numpy as np

from safe_rl_mpc.config import RobotConfig
from safe_rl_mpc.dynamics import continuous_dynamics, rk4_step, wrap_angle


def test_continuous_dynamics_and_rk4_straight_line():
    state = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    derivative = continuous_dynamics(state, np.zeros(2))
    assert np.allclose(derivative, [1.0, 0.0, 0.0, 0.0, 0.0])
    stepped = rk4_step(state, np.zeros(2), 0.1, RobotConfig())
    assert np.allclose(stepped, [0.1, 0.0, 0.0, 1.0, 0.0], atol=1.0e-10)


def test_rk4_respects_speed_bounds_and_wraps_heading():
    robot = RobotConfig(v_max=1.0)
    state = np.array([0.0, 0.0, np.pi - 0.01, 0.99, 0.5])
    stepped = rk4_step(state, [5.0, 0.0], 0.1, robot)
    assert stepped[3] == robot.v_max
    assert -np.pi <= stepped[2] < np.pi
    assert np.isclose(wrap_angle(3.0 * np.pi), -np.pi)
