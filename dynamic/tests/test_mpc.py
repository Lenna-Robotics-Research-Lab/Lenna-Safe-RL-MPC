import numpy as np

from safe_rl_mpc.config import CBFConfig, MPCConfig, RobotConfig
from safe_rl_mpc.controllers.unified_qp import UnifiedMPCQP, hocbf_terms
from safe_rl_mpc.envs.dynamic_navigation import MotionObstacle


def test_unified_qp_horizon_and_output_shape():
    robot = RobotConfig()
    config = MPCConfig(horizon=15, backend="osqp")
    obstacle = MotionObstacle(
        position=np.array([4.5, 2.0]),
        velocity=np.array([0.1, -0.2]),
        radius=0.25,
        dynamic=True,
    )
    controller = UnifiedMPCQP(robot, config, CBFConfig(safety_margin=0.06), 1, True)
    result = controller.solve(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0]),
        [obstacle],
    )
    assert result.success
    assert result.predicted_states.shape == (16, 5)
    assert result.control.shape == (2,)
    assert np.all(np.isfinite(result.control))
    assert result.backend == "osqp"


def test_stage_zero_hocbf_changes_approaching_control():
    robot = RobotConfig()
    mpc = MPCConfig(horizon=15, backend="osqp")
    cbf = CBFConfig(safety_margin=0.06, obstacle_acceleration_bound=0.0)
    obstacle = MotionObstacle(
        position=np.array([1.0, 0.0]),
        velocity=np.zeros(2),
        radius=0.25,
    )
    state = np.array([0.0, 0.0, 0.0, 0.8, 0.0])
    controller = UnifiedMPCQP(robot, mpc, cbf, 1, True)
    result = controller.solve(state, np.array([3.0, 0.0]), [obstacle])
    safe_radius = robot.radius + obstacle.radius + cbf.safety_margin
    values = hocbf_terms(
        state,
        result.control,
        obstacle,
        obstacle.position,
        safe_radius,
        mpc.cbf_gamma1,
        mpc.cbf_gamma2,
        0.0,
    )
    assert result.success
    assert result.control[0] < 0.0
    assert values[2] >= -5.0e-3


def test_nominal_mode_has_no_hocbf_slack():
    controller = UnifiedMPCQP(
        RobotConfig(), MPCConfig(horizon=15, backend="osqp"), CBFConfig(), 0, False
    )
    result = controller.solve(np.zeros(5), np.array([1.0, 0.0]), [])
    assert result.success
    assert result.safety_feasible
    assert result.max_hocbf_slack == 0.0
    assert np.isinf(result.min_hocbf_residual)
