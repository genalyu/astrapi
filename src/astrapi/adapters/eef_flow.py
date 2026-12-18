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
        goal[:3],
        Rotation.from_rotvec(goal[3:6]).as_matrix().T[:2].ravel(),
        goal[6] / (0.085 if torch_device is not None else 1.0),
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
    """Proximal clean-endpoint correction along a minimum-jerk time profile.

    Use the gradient of squared error in normalized action coordinates at
    predicted x0, without differentiating through the coupled velocity network.
    The fixed prefix and unselected channels receive zero direct correction.
    """
    v = velocity(x)
    result = x + dt * v
    clean = x - time * v
    guides = guide if isinstance(guide[0], tuple) else (guide,)
    n = x.shape[1]
    start = 0 if mask is None else jnp.sum(mask[0].astype(jnp.int32))
    for j, k, bias, scale, target in guides:
        span = jnp.maximum(k + 1 - start, 1)
        u = jnp.clip((jnp.arange(n) + 1 - start) / span, 0.0, 1.0)
        ramp = u**3 * (10 + u * (-15 + 6 * u))
        raw = jax.lax.dynamic_slice(clean[0], (k, j), (1, 10))[0]
        residual = target - (bias + (raw + 1) * scale)

        # Budget the peak derivative of the quintic ramp (1.875).
        # 3.5 cm and 15 degrees are the existing per-frame continuity floors.
        def limit(r, step):
            return r * jnp.minimum(
                1.0, step * span / (1.875 * jnp.maximum(jnp.linalg.norm(r), 1e-7))
            )

        residual = jnp.concatenate(
            (
                limit(residual[:3], 0.035),
                limit(residual[3:9], 0.26),
                jnp.clip(residual[9:], -0.01 * span / 1.875, 0.01 * span / 1.875),
            )
        )
        gain = 0.8 * jnp.clip(-dt / jnp.maximum(time, 1e-6), 0.0, 1.0) ** 2
        correction = ramp[:, None] * gain * residual / jnp.maximum(scale, 1e-6)
        chunk = jax.lax.dynamic_slice(result[0], (0, j), (n, 10))
        result = jax.lax.dynamic_update_slice(
            result, (chunk + correction).astype(x.dtype)[None], (0, 0, j)
        )
    return result
