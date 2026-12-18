"""Torch equivalent of eef_flow.update. UR gaps use an 85 mm normalized stroke."""

import torch


def step(x, time, dt, velocity, guide, mask):
    v = velocity(x)
    result = x + dt * v
    if guide is None:
        return result
    clean = x - time * v
    guides = guide if isinstance(guide[0], tuple) else (guide,)
    start = 0 if mask is None else mask[0].int().sum()
    for j, k, bias, scale, target in guides:
        span = torch.as_tensor(k + 1 - start, device=x.device).clamp_min(1)
        u = ((torch.arange(x.shape[1], device=x.device) + 1 - start) / span).clamp(0, 1)
        ramp = u**3 * (10 + u * (-15 + 6 * u))
        raw = clean[0, k, j : j + 10].float()
        residual = target - (bias + (raw + 1) * scale)

        def limit(r, step):
            return r * (
                step * span / (1.875 * torch.linalg.norm(r).clamp_min(1e-7))
            ).clamp_max(1)

        gap = 0.01 * span / (1.875 * 0.085)
        residual = torch.cat(
            (
                limit(residual[:3], 0.035),
                limit(residual[3:9], 0.26),
                residual[9:].clamp(-gap, gap),
            )
        )
        gain = 0.8 * (-dt / time.clamp_min(1e-6)).clamp(0, 1) ** 2
        correction = ramp[:, None] * gain * residual / scale.clamp_min(1e-6)
        result[0, :, j : j + 10] += correction.to(result.dtype)
    return result
