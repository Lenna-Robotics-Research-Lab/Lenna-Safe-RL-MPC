import numpy as np

from safe_rl_mpc.config import MPCConfig, RobotConfig
from safe_rl_mpc.controllers.mpc import NonlinearMPC
from safe_rl_mpc.envs.dynamic_navigation import MotionObstacle


def test_mpc_horizon_and_constant_velocity_prediction():
    robot = RobotConfig()
    config = MPCConfig(horizon=10, backend="scipy", max_iterations=35)
    obstacle = MotionObstacle(
        position=np.array([4.5, 2.0]),
        velocity=np.array([0.1, -0.2]),
        radius=0.25,
        dynamic=True,
    )
    assert np.allclose(obstacle.predicted_position(0.5), [4.55, 1.9])
    controller = NonlinearMPC(robot, config, obstacle_count=1)
    result = controller.solve(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0]),
        [obstacle],
    )
    assert result.predicted_states.shape == (11, 5)
    assert result.control.shape == (2,)
    assert np.all(np.isfinite(result.control))
    assert robot.acceleration_min <= result.control[0] <= robot.acceleration_max
