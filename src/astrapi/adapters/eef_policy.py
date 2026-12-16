"""One endpoint attempt per RTC refresh, so retries do not block the queue."""

import numpy as np
from ..async_control import anchor_slots
from .eef_stream import Stream, pose, reached
from .eef_flow import inputs


class EEFPolicy:
    def __init__(self, policy, stats, planner, emit):
        self.policy = policy
        self.device = (
            getattr(policy, "_pytorch_device", None)
            if getattr(policy, "_is_pytorch_model", False)
            else None
        )
        self.width = getattr(policy, "_rtc_physical_action_dim", 20)
        self.stats = stats
        self.stream = Stream(planner, emit)
        self.emit = emit
        self.reset()

    def reset(self):
        self.stream.reset()
        self.attempt = None
        self.sent = None

    def predict(self, request, predict, packet):
        meta = request["extra"]
        tick = meta["tick"]
        state = np.asarray(request["state"], float)
        if state.shape not in ((10,), (20,), (32,)) or not np.isfinite(state).all():
            raise ValueError("invalid state")
        state = state[: self.width]
        if self.sent:
            start, h = self.sent
            if meta.get("completed") == start and tick >= start + h:
                self.stream.finish(h)
                self.emit("measured", tick, meta.get("endpoint"))
            else:
                self.emit("missed_dispatch", start, h)
            self.sent = None
        target = self.stream.next(tick, state, meta["samples"], packet)
        kwargs = self.policy._sample_kwargs
        kwargs["guide"] = None
        if target is None:
            return predict(request)
        j, goal = target
        if self.attempt is not goal:
            self.attempt = goal
            self.slot = 0
        prefix = request["rtc"]["prefix_length"]
        h = anchor_slots(50, max(prefix, self.slot))[0]
        self.slot = h
        kwargs["guide"] = inputs(self.stats, state, j, goal, h, self.device)
        if self.device is not None:
            import torch

            saved = torch.cuda.get_rng_state(self.device)
        else:
            saved = self.policy._rng
        try:
            result = predict(request)
        finally:
            kwargs["guide"] = None
        actions = np.asarray(result["actions"])
        if (
            actions.shape != (50, len(request["state"]))
            or not np.isfinite(actions).all()
        ):
            raise ValueError("invalid actions")
        end = pose(actions[h - 1], j)
        if self.device is not None:
            end[6] *= 0.085  # UR 2F-85 normalized width to metres
        hit = reached(end, goal)
        self.emit(
            "prediction",
            tick,
            j,
            h,
            hit,
            float(np.linalg.norm(end[:3] - goal[:3])),
            goal.tolist(),
        )
        if hit:
            result["anchor_slot"] = h
            self.sent = (tick, h)
            self.slot = 0
            return result
        if h == 50:
            self.stream.finish(0)
        if self.device is not None:
            torch.cuda.set_rng_state(saved, self.device)
        else:
            self.policy._rng = saved
        return predict(request)
