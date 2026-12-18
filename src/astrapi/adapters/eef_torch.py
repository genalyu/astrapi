"""VTLA RTC: differentiate the EEF loss through the tactile-conditioned velocity."""

import torch


def step(x, time, dt, velocity, guide, mask):
    if guide is None:
        return x + dt * velocity(x)
    guides = guide if isinstance(guide[0], tuple) else (guide,)
    with torch.enable_grad():
        z = x.detach().requires_grad_()
        v = velocity(z)
        clean = (z - time * v).float()
        loss = 0.0
        for j, k, bias, scale, target in guides:
            a = bias + (clean[0, k, j : j + 10] + 1) * scale

            def unit(u):
                return torch.nn.functional.normalize(u, dim=0)

            u = unit(a[3:6])
            w = unit(torch.linalg.cross(u, a[6:9]))
            rot = torch.stack((u, torch.linalg.cross(w, u), w))
            loss += ((a[:3] - target[:3]) / 0.035).square().sum() / 2
            loss += (rot - target[3:12].reshape(3, 3)).square().sum() / (
                4 * (torch.pi / 18) ** 2
            )
            loss += torch.where(
                target[-1] != 0,
                ((a[9] - torch.where(target[-1] > 0, 0.0, 1.0)) / 0.1) ** 2 / 2,
                0.0,
            )
        loss += (
            0.25
            * (clean[:, 2:, :10] - 2 * clean[:, 1:-1, :10] + clean[:, :-2, :10])
            .square()
            .mean(-1)
            .sum()
        )
        (g,) = torch.autograd.grad(loss, z)
    if mask is not None:
        g = g.masked_fill(mask[..., None], 0)
    # Solve a regularized trajectory update. No correction crosses the RTC boundary.
    n = g.shape[1]
    eye = torch.eye(n, device=g.device, dtype=torch.float32)
    d = eye[2:] - 2 * eye[1:-1] + eye[:-2]
    kernel = torch.linalg.solve(eye + 16 * (d.T @ d), eye)
    g = kernel @ g.float()
    if mask is not None:
        g = torch.where(mask[..., None], 0.0, g)
    direction = g / (
        g.square().mean(dim=1, keepdim=True).sqrt() + 0.05 * g.square().mean().sqrt()
    ).clamp_min(1e-8)
    size = (2 * loss.detach() / (g * direction).sum().clamp_min(1e-8)).clamp(max=2)
    return x + dt * v.detach() - (0.5 * size * direction).to(x.dtype)
