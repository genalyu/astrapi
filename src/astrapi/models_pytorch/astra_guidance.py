"""First-action conditioning for the noise-to-data rectified flow."""
import math

import torch


def guided_sample(noise, velocity, num_steps, guide):
    if hasattr(guide, "loss"):
        return pose_guided_flow(noise, velocity, num_steps, guide)
    if callable(guide):
        return projected_flow(noise, velocity, num_steps, guide)
    target, mask, mode, strength = guide[:4]
    if mode == "hard_pose":
        if target.shape != noise.shape or mask.shape != target.shape or mask.dtype != torch.bool:
            raise ValueError("Expected a dense pose constraint")
        return projected_flow(noise,velocity,num_steps,lambda x: torch.where(mask,target,x))
    index = guide[4] if len(guide) == 5 else 0
    if index is None:
        index = slice(None)
    elif type(index) is not int or not 0 <= index < noise.shape[1]:
        raise ValueError("frame_index must be an integer within the action horizon")

    if num_steps < 1 or mode not in ("hard", "soft"):
        raise ValueError("Expected positive num_steps and hard or soft guidance")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    if target.shape != noise[:, index].shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("Expected target and boolean mask shaped [batch, action_dim]")
    if not torch.isfinite(target).all() or not mask.flatten(1).any(dim=-1).all():
        raise ValueError("Each guide requires a finite target and active coordinates")

    # Match the upstream Euler operation order and floating-point timestep grid.
    # In BF16 inference tiny timestep differences can change attention outputs.
    dt = torch.tensor(-1.0 / num_steps, device=noise.device, dtype=torch.float32)
    t = torch.ones((), device=noise.device, dtype=torch.float32)
    x = noise
    for step in range(num_steps):
        time = t.expand(noise.shape[0])
        if mode == "soft" and strength:
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                v = velocity(x, time)
                clean_first = x[:, index] - t * v[:, index]
                residual = (clean_first - target) * mask
                gradient, = torch.autograd.grad(0.5 * residual.square().sum(), x)
            x = x.detach() + dt * (v.detach() + strength * gradient)
        else:
            x = x + dt * velocity(x, time)
        t = t + dt
        if mode == "hard":
            next_t = (num_steps - step - 1) / num_steps
            fixed = (1 - next_t) * target + next_t * noise[:, index]
            x[:, index] = torch.where(mask, fixed, x[:, index])
    return x

def projected_flow(noise, velocity, num_steps, project):
    """Condition the first model evaluation and project each estimated clean endpoint."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    start = 0.99
    x = start*noise + (1-start)*project(torch.zeros_like(noise))
    for i in range(num_steps):
        t = start*(num_steps-i)/num_steps
        next_t = start*(num_steps-i-1)/num_steps
        v = velocity(x,torch.full((noise.shape[0],),t,device=noise.device))
        clean = project(x-t*v)
        x = clean if not next_t else clean + (next_t/t)*(x-clean)
    return x


def pose_guided_flow(noise, velocity, num_steps, guide):
    """Guide predicted clean poses through the denoiser Jacobian."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    x = noise
    for step in range(num_steps):
        t = 1 - step / num_steps
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            time = torch.full((x.shape[0],), t, device=x.device)
            v = velocity(x, time)
            clean = x - t * v
            loss = guide.loss(clean)
            gradient, = torch.autograd.grad(loss, x)

        # Balance action channels, then choose a correction from the linearized
        # loss decrease. Both the velocity and the guidance act on the noisy chunk.
        g = gradient.detach().float()
        channel_rms = g.square().mean(dim=1, keepdim=True).sqrt()
        damping = .05 * g.square().mean().sqrt()
        direction = g / (channel_rms + damping).clamp_min(1e-8)
        slope = (g * direction).sum().clamp_min(1e-8)
        step_size = (2 * loss.detach() / slope).clamp(max=2.)
        correction = guide.guidance_gain * step_size * direction
        x = x.detach() - v.detach() / num_steps - correction.to(x.dtype)
    return x
