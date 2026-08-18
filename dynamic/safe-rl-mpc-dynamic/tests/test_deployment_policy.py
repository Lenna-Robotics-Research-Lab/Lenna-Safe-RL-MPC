import numpy as np

from safe_rl_mpc.rl.deployment import ResidualSACSubgoalPolicy


class ConstantPolicy:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def act(self, observation, deterministic=True):
        return self.value.copy()


def test_residual_policy_blends_and_bounds_action():
    prior = ConstantPolicy([1.0, 0.0])
    agent = ConstantPolicy([0.0, 1.0])
    policy = ResidualSACSubgoalPolicy(agent, prior, 0.25)
    assert np.allclose(policy.act(np.zeros(1)), [0.75, 0.25])
    assert np.linalg.norm(policy.act(np.zeros(1))) <= 1.0
