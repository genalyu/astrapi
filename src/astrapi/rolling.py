"""Episode-scoped planner. plan(state, sensors, metadata, turn) returns (guide, global_step_to_action)."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import numpy as np


class RollingPlanner:
    def __init__(self, plan, horizon, action_dim):
        if min(horizon, action_dim) < 1:
            raise ValueError("Invalid action shape")
        self.plan = plan
        self.horizon = horizon
        self.action_dim = action_dim
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.episode = None
        self.pending = None

    def close(self):
        if self.pending:
            self.pending.cancel()
        self.worker.shutdown(wait=True)

    def window(self, policy, q, imgs, meta):
        step = meta["observed_step"]
        prefix = np.asarray(meta["committed"], dtype=float)
        if prefix.shape == (0,):
            prefix = prefix.reshape(0, self.action_dim)
        if (type(step) is not int or step < 0 or prefix.ndim != 2
                or prefix.shape[1] != self.action_dim or len(prefix) >= self.horizon
                or not np.isfinite(prefix).all()):
            raise ValueError("Invalid rolling window")
        if self.episode != meta["episode"]:
            if step != 0:
                raise ValueError("Unknown episode")
            if self.pending:
                self.pending.cancel()
            self.episode = meta["episode"]
            self.turn = 0
            self.active = self.pending = None
        boundary = step + len(prefix)
        def submit():
            self.pending = self.worker.submit(self.plan, deepcopy(q), deepcopy(imgs), deepcopy(meta), self.turn)
            self.source_step = step
            self.turn += 1

        if self.pending is None:
            submit()
        if self.active is None or self.pending.done() or max(self.active[1], default=0) <= boundary:
            self.active = self.pending.result()
            self.pending = None
        guide, points = self.active
        if guide["status"] == "move" and max(points) <= boundary and self.source_step < step:
            submit()
            self.active = self.pending.result()
            self.pending = None
            guide, points = self.active
        if guide["status"] == "done":
            return {"guide":guide}
        if max(points) <= boundary:
            raise ValueError("Astra plan ends inside committed prefix")
        if self.pending is None and self.source_step < step:
            submit()
        indices = {s-step-1:v for s,v in points.items() if step+len(prefix)<s<=step+self.horizon}
        if hasattr(policy, "condition_observation"):
            imgs = policy.condition_observation(imgs, guide, boundary)
        chunk = policy.window(q, imgs, indices, prefix)
        return {"guide":guide, "window":chunk.tolist(), "last_step":max(points),
                "target_poses":{s:v for s,v in points.items() if s>boundary},
                "observed_step":step, "anchor_steps":[step+i+1 for i in indices]}

def sample_window(policy, observation, horizon, action_dim, anchors, committed, *, encode=np.asarray, noise=None, condition_first=False):
    """Sample in policy input units. encode converts environment rows to raw policy actions."""
    fixed = dict(anchors)
    fixed.update(enumerate(committed))
    request = dict(observation)
    if fixed:
        values = np.zeros((horizon, action_dim), dtype=np.float32)
        mask = np.zeros(values.shape, dtype=bool)
        for i, row in fixed.items():
            row = np.asarray(row)
            if not 0 <= i < horizon or row.shape != (action_dim,) or not np.isfinite(row).all():
                raise ValueError("Invalid action anchor")
            values[i] = row
            mask[i] = True
        expected = np.asarray(encode(values))
        request["astra_guide"] = dict(action=expected, mask=mask, mode="hard_pose" if condition_first else "hard")
    result = policy.infer(request) if noise is None else policy.infer(request, noise=noise)
    actions = np.array(result["actions"], copy=True)
    if actions.shape != (horizon, action_dim) or not np.isfinite(actions).all():
        raise ValueError("Invalid policy output")
    if fixed:
        np.testing.assert_allclose(actions[mask], expected[mask], atol=1e-5, rtol=0)
        # Remove normalization round-off before the queue compares committed commands.
        actions[mask] = expected[mask]
    return actions
