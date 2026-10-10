"""Recovery must preserve failure reporting and reject unsafe predictions."""
import numpy as np
import pytest
from safe_rl_mpc.config import RobotConfig, MPCConfig, CBFConfig
from safe_rl_mpc.controllers.unified_qp import UnifiedMPCQP
from safe_rl_mpc.envs.dynamic_navigation import MotionObstacle


def controller(enabled=True):
    return UnifiedMPCQP(RobotConfig(), MPCConfig(cbf_failure_mpc_recovery=enabled),
                        CBFConfig(), 0, True)


def test_recovery_preserves_failure_feedback_and_retries_cbf(monkeypatch):
    c = controller()
    original = c._solve_qp
    calls = []
    def fail_once(*args):
        calls.append(c.use_hocbf)
        if len(calls) == 1:
            raise RuntimeError('forced CBF failure')
        return original(*args)
    monkeypatch.setattr(c, '_solve_qp', fail_once)
    result = c.solve(np.zeros(5), np.array([1., 0.]), [])
    assert result.backend.startswith('mpc_recovery_')
    assert not result.success and not result.safety_feasible
    assert c.use_hocbf
    next_result = c.solve(result.predicted_states[1], np.array([1., 0.]), [])
    assert next_result.success
    assert calls == [True, True]


def test_disabled_recovery_keeps_emergency_stop(monkeypatch):
    c = controller(False)
    def fail(*args):
        raise RuntimeError('forced CBF failure')
    monkeypatch.setattr(c, '_solve_qp', fail)
    result = c.solve(np.zeros(5), np.array([1., 0.]), [])
    assert result.backend == 'emergency_stop'


def test_nonlinear_recovery_screen():
    c = controller()
    c._validate_recovery(np.zeros(5), np.zeros((15, 2)), [])
    for controls in (np.full((15, 2), np.nan), np.full((15, 2), 100.)):
        with pytest.raises(ValueError):
            c._validate_recovery(np.zeros(5), controls, [])
    obstacle = MotionObstacle(np.array([.7, 0.]), np.array([-1., 0.]), .3, True)
    with pytest.raises(ValueError, match='obstacle clearance'):
        c._validate_recovery(np.zeros(5), np.zeros((15, 2)), [obstacle])
    # Zero actuator input still violates a state limit if the initial speed is excessive.
    state = np.array([0., 0., 0., c.robot.v_max + .1, 0.])
    with pytest.raises(ValueError, match='state limits'):
        c._validate_recovery(state, np.zeros((15, 2)), [])
