"""Exercise reward attribution through the actual hierarchical step loop."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from safe_rl_mpc.config import SystemConfig, load_config
from safe_rl_mpc.hierarchy import ABLATION_MODES, HierarchicalNavigationEnv


def run_interval(feedback, weights, backends, limit=4):
    config = SystemConfig()
    config.environment.optimization_feedback = feedback
    config.environment.qp_failure_penalty, config.environment.emergency_stop_penalty = weights
    config.environment.max_control_steps = limit
    env = HierarchicalNavigationEnv(config, ABLATION_MODES['E'])
    env.reset(seed=42, randomize=False)
    sequence = iter(backends)

    def solve(*args):
        backend = next(sequence)
        return SimpleNamespace(
            backend=backend, success=backend == 'osqp', message=backend,
            safety_feasible=backend == 'osqp', solve_time=0.001,
            predicted_states=np.zeros((2, 5)), control=np.zeros(2),
            min_hocbf_residual=0., max_hocbf_slack=0.,
            min_predicted_hocbf_residual=0.,
        )

    env.mpc.solve = solve
    return env, env.step(np.zeros(2))


@pytest.mark.parametrize('feedback', [False, True])
@pytest.mark.parametrize('limit,backends,expected', [
    (4, ['osqp'] * 4, 0.),
    (4, ['osqp', 'mpc_recovery_osqp', 'emergency_stop', 'osqp'], .5),
    (1, ['emergency_stop'], 1.5),
])
def test_penalty_and_physical_invariance(feedback, limit, backends, expected):
    baseline, (_, original, _, _, old_info) = run_interval(feedback, (0., 0.), backends, limit)
    shaped, (_, reward, _, _, info) = run_interval(feedback, (.5, 1.), backends, limit)
    assert reward == pytest.approx(original - expected)
    assert info['navigation_reward'] == original
    assert old_info['optimization_penalty'] == 0.
    assert info['optimization_penalty'] == expected
    np.testing.assert_array_equal(baseline.state, shaped.state)
    np.testing.assert_array_equal(baseline.applied_controls, shaped.applied_controls)
    assert info['optimization_status'] == old_info['optimization_status']


def test_feedback_does_not_change_reward():
    _, (obs_without, reward_without, *_) = run_interval(False, (.5, 1.), ['emergency_stop'] * 4)
    _, (obs_with, reward_with, *_) = run_interval(True, (.5, 1.), ['emergency_stop'] * 4)
    assert reward_with == reward_without
    np.testing.assert_array_equal(obs_with[:-1], obs_without)
    assert obs_with[-1] == 0.


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
@pytest.mark.parametrize('name', ['qp_failure_penalty', 'emergency_stop_penalty'])
def test_invalid_weights_rejected(name, value):
    config = SystemConfig()
    setattr(config.environment, name, value)
    with pytest.raises(ValueError, match=name):
        HierarchicalNavigationEnv(config, ABLATION_MODES['E'])


def test_ablation_configs_only_change_experimental_factors():
    base = load_config('configs/optimization_aware.yaml').to_dict()
    for feedback in (False, True):
        for penalty in (False, True):
            variant = f'{"feedback" if feedback else "no_feedback"}_{"penalty" if penalty else "no_penalty"}'
            actual = load_config(f'configs/ablation_{variant}.yaml').to_dict()
            expected = deepcopy(base)
            expected['environment'].update(optimization_feedback=feedback,
                qp_failure_penalty=.5 if penalty else 0., emergency_stop_penalty=1. if penalty else 0.)
            assert actual == expected
