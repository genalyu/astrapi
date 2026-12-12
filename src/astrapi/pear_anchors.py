"""PEAR LIBERO numerical protocol, extended to ordered delta rows."""

import numpy as np
from scipy.spatial.transform import Rotation


def base_pose(state, base):
    origin, axes = base
    xyz = axes.T @ (np.asarray(state[:3]) - origin) * 100
    r = axes.T @ Rotation.from_rotvec(state[3:6]).as_matrix()
    sp = np.clip(-r[2, 0], -1.0, 1.0)
    roll, yaw = (
        (np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0]))
        if abs(sp) < 1.0 - 1e-9
        else (0.0, np.arctan2(-r[0, 1], r[1, 1]))
    )
    return np.r_[xyz, roll, np.arcsin(sp), yaw]


def observation(state, base):
    pose = base_pose(state, base)
    return [
        *pose[:3].round(1).tolist(),
        *pose[3:].round(2).tolist(),
        round(float(abs(state[6] - state[7]) * 100), 1),
    ]


def world_route(state, base, rows):
    origin, axes = base
    # Anchor the entire route to the observation that prompted it, never the reply time.
    poses = base_pose(state, base) + np.cumsum(rows[:, :6], axis=0)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite accumulated anchor")
    xyz = origin + (poses[:, :3] / 100) @ axes.T
    rot = (
        Rotation.from_matrix(axes) * Rotation.from_euler("xyz", poses[:, 3:])
    ).as_rotvec()
    return list(np.column_stack((xyz, rot, -np.sign(rows[:, 6]))))
