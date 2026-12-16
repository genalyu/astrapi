"""One endpoint attempt per RTC refresh, so retries do not block the queue."""

import numpy as np
from ..async_control import anchor_slots
from .eef_stream import Stream, pose, reached
from .eef_flow import inputs


class EEFPolicy:
    def __init__(self, policy, stats, planner, emit):
        self.policy = policy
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
        if state.shape != (20,) or not np.isfinite(state).all():
            raise ValueError("invalid state")
        if self.sent:
            start, h = self.sent
            if meta.get("completed") == start and tick >= start + h:
                self.stream.finish(h)
                self.emit("measured", tick, meta.get("endpoint"))
            else:
                self.emit("missed_dispatch", start, h)
            self.sent = None
        target = self.stream.next(
            tick, state, meta["samples"], packet, meta.get("grasp")
        )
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
        kwargs["guide"] = inputs(self.stats, state, j, goal, h)
        saved = self.policy._rng
        try:
            result = predict(request)
        finally:
            kwargs["guide"] = None
        actions = np.asarray(result["actions"])
        if actions.shape != (50, 20) or not np.isfinite(actions).all():
            raise ValueError("invalid actions")
        end = pose(actions[h - 1], j)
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
        self.policy._rng = saved
        return predict(request)
