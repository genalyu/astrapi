"""World-frame TCP constraints for LIBERO."""

import numpy as np
from scipy.spatial.transform import Rotation


def error(target, actual):
    return np.r_[
        target[:3] - actual[:3],
        (
            Rotation.from_rotvec(target[3:6]) * Rotation.from_rotvec(actual[3:6]).inv()
        ).as_rotvec(),
    ]


def anchor_matches(pose, goal, config, *, measured):
    """Shared geometric thresholds. Predicted action contains no measured finger gap."""
    diff = error(goal, pose)
    if goal[6] == 0:
        # A hold has no target gap. Its native command is exactly zero.
        grip_ok = measured or pose[6] == 0
    elif measured:
        width = abs(pose[6] - pose[7])
        grip_ok = width > 0.04 if goal[6] < 0 else width <= 0.04
    else:
        # PandaGripper.format_action uses sign. Zero is a hold, not an open/close.
        grip_ok = pose[6] * goal[6] > 0
    return bool(
        grip_ok
        and np.linalg.norm(diff[:3]) <= config["position_tolerance_m"]
        and np.linalg.norm(diff[3:]) <= np.deg2rad(config["orientation_tolerance_deg"])
    )


class OSCGuidance:
    """Differentiable loss on accumulated world-frame poses."""

    def __init__(self, state, scale, targets, stats):
        self.state = state
        self.scale = scale
        self.targets = sorted(targets.items())
        self.lo = np.asarray(stats.q01)
        self.span = np.asarray(stats.q99) - self.lo + 1e-6

    def loss(self, latent):
        import torch

        def tensor(value):
            return torch.as_tensor(value, device=latent.device, dtype=torch.float32)

        raw = (latent[0, :, :7].float() + 1) * tensor(self.span) / 2 + tensor(self.lo)
        rows = raw + (raw.clamp(-1, 1) - raw).detach()
        pos = tensor(self.state[:3])
        rot = tensor(Rotation.from_rotvec(self.state[3:6]).as_matrix())
        scale = tensor(self.scale)
        targets = dict(self.targets)
        loss = rows.sum() * 0
        # Rodrigues in FP32, batched over the horizon. sinc is regular at zero.
        with torch.autocast(device_type=latent.device.type, enabled=False):
            v = rows[:, 3:6] * scale[3:]
            x, y, z = v.unbind(-1)
            zero = torch.zeros_like(x)
            skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(
                -1, 3, 3
            )
            theta = v.norm(dim=-1)[:, None, None] / torch.pi
            increments = (
                torch.eye(3, device=v.device)
                + theta.sinc() * skew
                + 0.5 * (theta / 2).sinc().square() * (skew @ skew)
            )
        for i, row in enumerate(rows):
            pos = pos + row[:3] * scale[:3]
            rot = increments[i] @ rot
            if i in targets:
                goal = targets[i]
                desired = tensor(Rotation.from_rotvec(goal[3:6]).as_matrix())
                loss = (
                    loss
                    + ((pos - tensor(goal[:3])) / self.position_tol).square().sum() / 2
                )
                loss = loss + (rot - desired).square().sum() / (4 * self.angle_tol**2)
                if goal[6] != 0:
                    loss = loss + ((row[6] - float(goal[6])) / 0.25).square() / 2
        if self.hold_grip and len(targets) == 1:
            index, goal = self.targets[0]
            width = abs(self.state[6] - self.state[7])
            if (goal[6] < 0 and width > 0.055) or (goal[6] > 0 and width < 0.045):
                loss = (
                    loss + ((rows[: index + 1, 6] - goal[6]) / 0.25).square().mean() / 2
                )
        return loss
