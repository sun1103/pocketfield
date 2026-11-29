from __future__ import annotations

import numpy as np


def parse_float_list(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected a comma-separated list of floats.")
    return values


def parse_center(raw: str) -> np.ndarray:
    values = parse_float_list(raw)
    if len(values) != 3:
        raise ValueError("--center must have exactly three values: x,y,z")
    return np.array(values, dtype=np.float64)


def fibonacci_directions(n: int) -> np.ndarray:
    if n < 4:
        raise ValueError("At least 4 samples are required.")
    indices = np.arange(n, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - (2.0 * indices + 1.0) / n
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden_angle * indices
    directions = np.column_stack((np.cos(theta) * radius, np.sin(theta) * radius, z))
    return directions.astype(np.float64)


def cone_directions(axis: np.ndarray, half_angle_deg: float, n: int) -> np.ndarray:
    """Deterministic golden-angle directions inside a cone around *axis*.

    The polar angle runs from 0 (on the axis) to *half_angle_deg*; azimuths use
    the golden angle, so the samples are evenly spread without clustering.
    """
    if n < 1:
        raise ValueError("At least one cone direction is required.")
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("Cone axis must be non-zero.")
    axis = axis / norm
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(axis, e1)

    half = np.radians(float(half_angle_deg))
    if n == 1:
        cos_theta = np.array([1.0], dtype=np.float64)
    else:
        cos_theta = 1.0 - (1.0 - np.cos(half)) * np.arange(n, dtype=np.float64) / (n - 1)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(n, dtype=np.float64)
    directions = (
        np.cos(theta)[:, None] * axis[None, :]
        + np.sin(theta)[:, None]
        * (np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :])
    )
    return directions.astype(np.float64)


def shell_points(center: np.ndarray, shells: list[float], directions: np.ndarray) -> np.ndarray:
    shell_array = np.asarray(shells, dtype=np.float64)
    if np.any(shell_array <= 0):
        raise ValueError("Shell radii must be positive.")
    return center[None, None, :] + shell_array[:, None, None] * directions[None, :, :]

