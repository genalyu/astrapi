"""VTLA RTC: differentiate the EEF loss through the tactile-conditioned velocity."""

import torch


def step(x, time, dt, velocity, guide, mask):
    if guide is None:
        return x + dt * velocity(x)
    j, k, bias, scale, target = guide
    with torch.enable_grad():
        z = x.detach().requires_grad_()
        v = velocity(z)
        a = bias + ((z - time * v)[0, k, j : j + 10].float() + 1) * scale

        def unit(u):
            return torch.nn.functional.normalize(u, dim=0)

        u = unit(a[3:6])
        w = unit(torch.linalg.cross(u, a[6:9]))
        rot = torch.stack((u, torch.linalg.cross(w, u), w))
        loss = ((a[:3] - target[:3]) / 0.035).square().sum() / 2
        loss += (rot - target[3:12].reshape(3, 3)).square().sum() / (
            4 * (torch.pi / 18) ** 2
        )
        loss += torch.where(
            target[-1] != 0,
            ((a[9] - torch.where(target[-1] > 0, 0.0, 1.0)) / 0.1) ** 2 / 2,
            0.0,
        )
        (g,) = torch.autograd.grad(loss, z)
    if mask is not None:
        g = g.masked_fill(mask[..., None], 0)
    direction = g / (
        g.square().mean(dim=1, keepdim=True).sqrt() + 0.05 * g.square().mean().sqrt()
    ).clamp_min(1e-8)
    size = (2 * loss.detach() / (g * direction).sum().clamp_min(1e-8)).clamp(max=2)
    return x + dt * v.detach() - 0.5 * size * direction
