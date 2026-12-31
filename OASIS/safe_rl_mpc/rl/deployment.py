"""Safety-conscious deployment wrapper for the learned SAC subgoal actor."""

from __future__ import annotations

import numpy as np

from ..scenarios import adapt_policy_observation


class ResidualSACSubgoalPolicy:
    """Blend a bounded SAC residual with a velocity-aware waypoint prior.

    Short validation training runs do not cover the full continuous crowd
    state space.  The prior supplies a stable action outside that support;
    SAC still changes the commanded waypoint by ``residual_weight``.  This is
    an explicit deployment assumption, not a safety guarantee—the HOCBF-QP
    remains the safety layer.
    """

    def __init__(self, agent, prior, residual_weight: float = 0.20) -> None:
        if not 0.0 <= residual_weight <= 1.0:
            raise ValueError("residual_weight must be in [0, 1]")
        self.agent = agent
        self.prior = prior
        self.residual_weight = float(residual_weight)

    def act(self, observation, deterministic=True):
        prior_action = np.asarray(self.prior.act(observation), dtype=np.float64)
        expected_size = getattr(self.agent, "observation_size", None)
        policy_observation = (
            adapt_policy_observation(observation, expected_size)
            if expected_size is not None
            else observation
        )
        learned_action = np.asarray(
            self.agent.act(policy_observation, deterministic=deterministic), dtype=np.float64
        )
        action = (1.0 - self.residual_weight) * prior_action + self.residual_weight * learned_action
        norm = float(np.linalg.norm(action))
        if norm > 1.0:
            action /= norm
        return action.astype(np.float32)
