import numpy as np

from safe_rl_mpc.config import CBFConfig, RobotConfig
from safe_rl_mpc.controllers.cbf import CBFSafetyFilter
from safe_rl_mpc.envs.dynamic_navigation import MotionObstacle


def test_approaching_obstacle_requires_stronger_braking_and_qp_is_feasible():
    robot = RobotConfig()
    cbf = CBFSafetyFilter(
        robot, CBFConfig(backend="scipy", predictive_guard_horizon=0.0)
    )
    state = np.array([0.0, 0.0, 0.0, 0.8, 0.0])
    static = MotionObstacle(np.array([1.13, 0.0]), np.zeros(2), 0.28)
    approaching = MotionObstacle(
        np.array([1.13, 0.0]), np.array([-0.3, 0.0]), 0.28, dynamic=True
    )
    _, static_rhs, _ = cbf.constraint_matrices(state, [static])
    matrix, moving_rhs, _ = cbf.constraint_matrices(state, [approaching])
    assert moving_rhs[0] > static_rhs[0]
    result = cbf.filter(state, np.array([1.2, 0.0]), [approaching])
    assert result.success
    assert result.intervened
    assert result.control[0] < 0.0
    assert np.min(matrix @ result.control - moving_rhs) >= -cbf.config.tolerance


def test_far_obstacle_leaves_nominal_action_unchanged():
    cbf = CBFSafetyFilter(RobotConfig(), CBFConfig(backend="scipy"))
    state = np.zeros(5)
    obstacle = MotionObstacle(np.array([5.0, 0.0]), np.zeros(2), 0.3)
    nominal = np.array([0.4, -0.2])
    result = cbf.filter(state, nominal, [obstacle])
    assert result.success
    assert np.allclose(result.control, nominal, atol=1.0e-7)
