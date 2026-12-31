"""Scenario loading and padded policy-observation validation.

Policies use fixed-capacity seven-feature obstacle slots with validity flags.
The controller and collision checker receive only real obstacles.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import yaml

from .config import SystemConfig


@dataclass(frozen=True)
class ScenarioDefinition:
    """One named set of configuration overrides."""

    identifier: str
    description: str
    overrides: Dict[str, Any]
    seed_offset: int = 0


def _merge_dataclass(instance: Any, values: Mapping[str, Any], prefix: str = "") -> None:
    if not is_dataclass(instance):
        raise TypeError("scenario override target must be a dataclass")
    valid = {item.name for item in fields(instance)}
    for key, value in values.items():
        path = "{}.{}".format(prefix, key) if prefix else key
        if key not in valid:
            raise KeyError("Unknown scenario configuration key: {}".format(path))
        current = getattr(instance, key)
        if is_dataclass(current):
            if not isinstance(value, Mapping):
                raise TypeError("Scenario override {} must be a mapping".format(path))
            _merge_dataclass(current, value, path)
        else:
            if isinstance(current, tuple) and isinstance(value, Sequence) and not isinstance(value, str):
                value = tuple(value)
            setattr(instance, key, value)


def apply_scenario(base: SystemConfig, scenario: ScenarioDefinition) -> SystemConfig:
    """Return an independent config with ``scenario`` overrides applied."""

    result = deepcopy(base)
    _merge_dataclass(result, scenario.overrides)
    return result


def load_scenario_suite(path: str | Path) -> List[ScenarioDefinition]:
    """Load and validate a YAML list under the top-level ``scenarios`` key."""

    with Path(path).open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    if not isinstance(document, Mapping) or not isinstance(document.get("scenarios"), list):
        raise ValueError("Scenario suite must contain a top-level 'scenarios' list")
    definitions: List[ScenarioDefinition] = []
    seen = set()
    for index, item in enumerate(document["scenarios"]):
        if not isinstance(item, Mapping):
            raise TypeError("Scenario {} must be a mapping".format(index))
        identifier = str(item.get("id", "")).strip()
        if not identifier:
            raise ValueError("Scenario {} has no non-empty id".format(index))
        if identifier in seen:
            raise ValueError("Duplicate scenario id: {}".format(identifier))
        overrides = item.get("overrides", {})
        if not isinstance(overrides, Mapping):
            raise TypeError("Scenario {} overrides must be a mapping".format(identifier))
        seen.add(identifier)
        definitions.append(
            ScenarioDefinition(
                identifier=identifier,
                description=str(item.get("description", "")),
                overrides=dict(overrides),
                seed_offset=int(item.get("seed_offset", 1000 * index)),
            )
        )
    return definitions

def adapt_policy_observation(
    observation: np.ndarray,
    target_size: int,
) -> np.ndarray:
    """Adapt optional feedback for the padded seven-feature format.

    Environment and checkpoint must use the same obstacle capacity.
    Actual obstacle counts may differ because unused slots are padded.
    """

    if np.asarray(observation).size == target_size:
        return np.asarray(observation, dtype=np.float32).copy()

    def split_size(size: int):
        remaining = size - 4
        if remaining < 7:
            raise ValueError("Observation must have at least one slot")

        capacity, remainder = divmod(remaining, 7)
        if remainder not in (0, 1):
            raise ValueError(
                "Expected observation size 4 + 7*N or 5 + 7*N"
            )

        return capacity, bool(remainder)

    values = np.asarray(observation, dtype=np.float32).reshape(-1)

    # History appends 25 values after the ordinary padded observation/status.
    # A legacy policy consumes the same current observation without this tail.
    if (values.size - 4) % 7 == 5 and (target_size - 4) % 7 in (0, 1):
        values = values[:-25]
    source_capacity, source_feedback = split_size(values.size)
    target_capacity, target_feedback = split_size(int(target_size))

    if source_capacity != target_capacity:
        raise ValueError(
            f"Environment capacity is {source_capacity}, "
            f"but checkpoint capacity is {target_capacity}. "
            "Use the checkpoint's policy_obstacle_capacity."
        )

    if target_feedback and not source_feedback:
        raise ValueError(
            "This checkpoint requires optimization feedback. "
            "Enable environment.optimization_feedback."
        )

    if source_feedback and not target_feedback:
        return values[:-1].copy()

    return values.copy()
# def _adapt_policy_observation(
#     observation: np.ndarray,
#     target_size: int,
#     prefix_size: int = 4,
#     obstacle_slot_size: int = 6,
# ) -> np.ndarray:
#     """Resize the obstacle-slot portion of an observation for a saved actor.

#     The first four entries (goal and robot motion) are always retained.  When
#     too many obstacles are present, the nearest slots are kept because
#     ``DynamicNavigationEnv.observation`` already orders them by distance.
#     Missing slots are represented as stationary obstacles outside the normal
#     sensor range.  This adapter is an evaluation convenience, not a substitute
#     for training with the intended maximum crowd density.
#     """

#     values = np.asarray(observation, dtype=np.float32).reshape(-1)
#     if target_size < prefix_size or (target_size - prefix_size) % obstacle_slot_size:
#         raise ValueError("target_size is incompatible with the obstacle-slot observation format")
#     if len(values) < prefix_size or (len(values) - prefix_size) % obstacle_slot_size:
#         raise ValueError("observation is incompatible with the obstacle-slot format")
#     if len(values) == target_size:
#         return values.copy()

#     target_slots = (target_size - prefix_size) // obstacle_slot_size
#     current_slots = (len(values) - prefix_size) // obstacle_slot_size
#     result = np.empty(target_size, dtype=np.float32)
#     result[:prefix_size] = values[:prefix_size]
#     keep = min(current_slots, target_slots)
#     kept_values = keep * obstacle_slot_size
#     result[prefix_size : prefix_size + kept_values] = values[
#         prefix_size : prefix_size + kept_values
#     ]
#     # [relative x, relative y, clearance, relative vx, relative vy, dynamic]
#     far_slot = np.asarray([2.5, 2.5, 2.5, 0.0, 0.0, 0.0], dtype=np.float32)
#     for slot in range(keep, target_slots):
#         start = prefix_size + slot * obstacle_slot_size
#         result[start : start + obstacle_slot_size] = far_slot
#     return result

# def adapt_policy_observation(
#     observation: np.ndarray,
#     target_size: int,
#     prefix_size: int = 4,
#     obstacle_slot_size: int = 6,
# ) -> np.ndarray:
#     """Adapt obstacle slots while preserving optimization feedback."""

#     def has_feedback(size: int) -> bool:
#         remaining = size - prefix_size
#         if remaining < 0:
#             raise ValueError("Observation is shorter than its fixed prefix")

#         remainder = remaining % obstacle_slot_size

#         if remainder == 0:
#             return False
#         if remainder == 1:
#             return True

#         raise ValueError(
#             "Expected observation size 4 + 6*N or 5 + 6*N"
#         )

#     values = np.asarray(observation, dtype=np.float32).reshape(-1)

#     source_has_feedback = has_feedback(len(values))
#     target_has_feedback = has_feedback(target_size)

#     if target_has_feedback and not source_has_feedback:
#         raise ValueError(
#             "This checkpoint requires optimization feedback. "
#             "Enable environment.optimization_feedback."
#         )

#     # Remove only the status feature before adapting obstacle slots.
#     source_base = values[:-1] if source_has_feedback else values
#     target_base_size = target_size - int(target_has_feedback)

#     result = _adapt_policy_observation(
#         source_base,
#         target_base_size,
#         prefix_size,
#         obstacle_slot_size,
#     )

#     if target_has_feedback:
#         result = np.concatenate([result, values[-1:]])

#     return result.astype(np.float32, copy=False)
