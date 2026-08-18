"""Differential-drive second-order dynamics and numerical integration."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import RobotConfig


STATE_SIZE = 5
CONTROL_SIZE = 2


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap radians to [-pi, pi)."""

    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def continuous_dynamics(state: Iterable[float], control: Iterable[float]) -> np.ndarray:
    """Return x_dot for state [x, y, theta, v, omega] and input [a, alpha]."""

    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    if x.shape != (STATE_SIZE,) or u.shape != (CONTROL_SIZE,):
        raise ValueError("Expected state shape (5,) and control shape (2,).")
    theta, speed, yaw_rate = x[2], x[3], x[4]
    return np.array(
        [
            speed * np.cos(theta),
            speed * np.sin(theta),
            yaw_rate,
            u[0],
            u[1],
        ],
        dtype=np.float64,
    )


def rk4_step(
    state: Iterable[float],
    control: Iterable[float],
    dt: float,
    robot: RobotConfig | None = None,
) -> np.ndarray:
    """Advance the nonlinear dynamics by one fixed RK4 step."""

    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    k1 = continuous_dynamics(x, u)
    k2 = continuous_dynamics(x + 0.5 * dt * k1, u)
    k3 = continuous_dynamics(x + 0.5 * dt * k2, u)
    k4 = continuous_dynamics(x + dt * k3, u)
    result = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    result[2] = wrap_angle(result[2])
    if robot is not None:
        result[3] = np.clip(result[3], robot.v_min, robot.v_max)
        result[4] = np.clip(result[4], robot.omega_min, robot.omega_max)
    return result


def clip_control(control: Iterable[float], robot: RobotConfig) -> np.ndarray:
    """Clip acceleration commands to physical actuator limits."""

    u = np.asarray(control, dtype=np.float64).copy()
    return np.clip(
        u,
        [robot.acceleration_min, robot.angular_acceleration_min],
        [robot.acceleration_max, robot.angular_acceleration_max],
    )


def body_to_world(vector: Iterable[float], heading: float) -> np.ndarray:
    """Rotate a planar vector from body coordinates to world coordinates."""

    vec = np.asarray(vector, dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def world_to_body(vector: Iterable[float], heading: float) -> np.ndarray:
    """Rotate a planar vector from world coordinates to body coordinates."""

    vec = np.asarray(vector, dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1]])
