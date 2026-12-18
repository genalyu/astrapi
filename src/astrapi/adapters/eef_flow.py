"""Dual-arm EEF loss for a fixed-length JAX sampler. Optional JAX dependency."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation


def inputs(stats, state, j, goal, h, torch_device=None):
    # Absolute XYZ and rotation columns are trained as deltas; gap is absolute.
    start = np.array(state[j : j + 10], np.float32)
    start[9] = 0
    sl = slice(j, j + 10)
    lo = stats.q01[sl]
    span = stats.q99[sl] - lo + 1e-6
    target = np.r_[
        goal[:3], Rotation.from_rotvec(goal[3:6]).as_matrix().T.ravel(), goal[6]
    ]
    if torch_device is not None:
        import torch

        return (
            j,
            h - 1,
            *(
                torch.as_tensor(t, device=torch_device, dtype=torch.float32)
                for t in (start + lo, span / 2, target)
            ),
        )
    return tuple(
        map(
            jnp.asarray,
            (
                j,
                h - 1,
                np.float32(start + lo),
                np.float32(span / 2),
                np.float32(target),
            ),
        )
    )


def update(x, time, dt, velocity, guide, mask):
    """pose_guided_flow in JAX, differentiating through the velocity network."""
    guides = guide if isinstance(guide[0], tuple) else (guide,)

    def unit(a):
        return a / jnp.sqrt(jnp.maximum(a @ a, 1e-12))

    def objective(z):
        v = velocity(z)
        clean = z - time * v
        loss = 0.0
        for j, k, bias, scale, target in guides:
            raw = jax.lax.dynamic_slice(clean[0], (k, j), (1, 10))[0]
            a = bias + (raw + 1) * scale
            u = unit(a[3:6])
            w = unit(jnp.cross(u, a[6:9]))
            rot = jnp.stack((u, jnp.cross(w, u), w))
            loss += jnp.sum(((a[:3] - target[:3]) / 0.035) ** 2) / 2
            loss += jnp.sum((rot - target[3:12].reshape(3, 3)) ** 2) / (
                4 * jnp.deg2rad(10.0) ** 2
            )
            # Convert the sign convention to a continuous physical opening.
            loss += jnp.where(
                target[-1] != 0,
                ((a[9] - jnp.where(target[-1] > 0, 0.0, 0.08)) / 0.01) ** 2 / 2,
                0.0,
            )
        accel = clean[:, 2:, :20] - 2 * clean[:, 1:-1, :20] + clean[:, :-2, :20]
        loss += 0.25 * jnp.mean(accel**2, axis=-1).sum()
        return loss, v

    (loss, v), g = jax.value_and_grad(objective, has_aux=True)(x)
    if mask is not None:
        g = jnp.where(mask[..., None], 0.0, g)
    # Solve a regularized trajectory update. No correction crosses the RTC boundary.
    n = g.shape[1]
    eye = jnp.eye(n)
    d = eye[2:] - 2 * eye[1:-1] + eye[:-2]
    kernel = jnp.linalg.solve(eye + 16 * (d.T @ d), eye)
    g = kernel @ g
    if mask is not None:
        g = jnp.where(mask[..., None], 0.0, g)
    rms = jnp.sqrt(jnp.mean(g * g, axis=1, keepdims=True))
    direction = g / jnp.maximum(rms + 0.05 * jnp.sqrt(jnp.mean(g * g)), 1e-8)
    size = jnp.minimum(2.0, 2 * loss / jnp.maximum(jnp.sum(g * direction), 1e-8))
    return x + dt * v - 0.5 * size * direction
