"""Second-order unicycle dynamics."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import RobotConfig


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def continuous_dynamics(state: Iterable[float], control: Iterable[float]) -> np.ndarray:
    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    if x.shape != (5,) or u.shape != (2,):
        raise ValueError("state must be (5,) and control must be (2,)")
    return np.array(
        [x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[4], u[0], u[1]],
        dtype=np.float64,
    )


def rk4_step(state, control, dt: float, robot: RobotConfig | None = None) -> np.ndarray:
    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    k1 = continuous_dynamics(x, u)
    k2 = continuous_dynamics(x + 0.5 * dt * k1, u)
    k3 = continuous_dynamics(x + 0.5 * dt * k2, u)
    k4 = continuous_dynamics(x + dt * k3, u)
    out = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    out[2] = wrap_angle(out[2])
    if robot is not None:
        out[3] = np.clip(out[3], robot.v_min, robot.v_max)
        out[4] = np.clip(out[4], robot.omega_min, robot.omega_max)
    return out


def body_to_world(vector, heading: float) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def world_to_body(vector, heading: float) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]])
