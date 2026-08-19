import numpy as np

from safe_rl_mpc.config import SystemConfig
from safe_rl_mpc.scenarios import (
    ScenarioDefinition,
    adapt_policy_observation,
    apply_scenario,
    load_scenario_suite,
)


def test_scenario_override_does_not_mutate_base():
    base = SystemConfig()
    definition = ScenarioDefinition(
        "dense", "test", {"dynamic_obstacles": {"count": 6, "speed": 0.7}}
    )
    changed = apply_scenario(base, definition)
    assert base.dynamic_obstacles.count == 3
    assert changed.dynamic_obstacles.count == 6
    assert changed.dynamic_obstacles.speed == 0.7


def test_observation_adapter_keeps_nearest_slots_and_pads():
    prefix = np.arange(4, dtype=np.float32)
    slots = np.arange(18, dtype=np.float32).reshape(3, 6)
    observation = np.concatenate([prefix, slots.reshape(-1)])
    truncated = adapt_policy_observation(observation, 4 + 2 * 6)
    assert np.allclose(truncated[:4], prefix)
    assert np.allclose(truncated[4:], slots[:2].reshape(-1))

    padded = adapt_policy_observation(observation[:10], 4 + 2 * 6)
    assert np.allclose(padded[4:10], slots[0])
    assert np.allclose(padded[10:], [2.5, 2.5, 2.5, 0.0, 0.0, 0.0])


def test_supplied_scenario_suite_loads():
    scenarios = load_scenario_suite("configs/scenario_suite.yaml")
    assert [item.identifier for item in scenarios] == [
        "nominal_mixed",
        "static_slalom",
        "dense_mixed",
        "fast_crossing",
        "noisy_uncertain",
    ]
