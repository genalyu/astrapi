"""One endpoint attempt per RTC refresh, so retries do not block the queue."""

import numpy as np
import os
from pathlib import Path
import time
from scipy.spatial.transform import Rotation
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
        target = self.stream.next(
            tick, state, meta["samples"], packet, meta.get("planning")
        )
        kwargs = self.policy._sample_kwargs
        kwargs["guide"] = None
        if target is None:
            return predict(request)
        signature = tuple(id(goal) for j, goal in target)
        if self.attempt != signature:
            self.attempt = signature
            self.slot = 0
            self.stream.failures = 0
        prefix = request["rtc"]["prefix_length"]
        slots = anchor_slots(
            50, max(prefix, self.slot), int(os.getenv("ASTRAPI_STRIDE", "10"))
        )
        if not slots:
            return predict(request)
        h = slots[0]
        self.slot = h
        guides = tuple(
            inputs(self.stats, state, j, goal, h, self.device) for j, goal in target
        )
        kwargs["guide"] = guides[0] if len(guides) == 1 else guides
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
        # Compare identical draws, and retain the native trajectory of free arms.
        if self.device is not None:
            torch.cuda.set_rng_state(saved, self.device)
        else:
            self.policy._rng = saved
        baseline = predict(request)
        native = np.asarray(baseline["actions"])
        if native.shape != actions.shape or not np.isfinite(native).all():
            raise ValueError("invalid reference trajectory")
        raw = actions.copy()
        actions = actions.copy()
        for j in range(0, self.width, 10):
            if all(j != offset for offset, _ in target):
                actions[:, j : j + 10] = native[:, j : j + 10]
        if prefix and not np.array_equal(actions[:prefix], native[:prefix]):
            raise ValueError("changed RTC prefix")
        result = dict(result, actions=actions.tolist())
        hit = True
        for j, goal in target:
            end = pose(actions[h - 1], j)
            if self.device is not None:
                end[6] *= 0.085
            ok = reached(end, goal)
            self.emit(
                "eef_error",
                tick,
                j,
                h,
                float(abs(end[6] - goal[6])),
                float(
                    (
                        Rotation.from_rotvec(end[3:6])
                        * Rotation.from_rotvec(goal[3:6]).inv()
                    ).magnitude()
                ),
            )
            self.emit(
                "prediction",
                tick,
                j,
                h,
                ok,
                float(np.linalg.norm(end[:3] - goal[:3])),
                goal.tolist(),
            )
            hit = hit and ok
        if hit:
            for j in range(0, self.width, 10):
                path = np.array([pose(state, j)] + [pose(a, j) for a in actions])
                delta = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
                rot = Rotation.from_rotvec(path[:, 3:6])
                turn = (rot[1:] * rot[:-1].inv()).magnitude()
                for kind, steps, floor in (
                    ("translation", delta, 0.035),
                    (
                        "acceleration",
                        np.linalg.norm(np.diff(path[:, :3], n=2, axis=0), axis=1),
                        0.035,
                    ),
                    ("rotation", turn, np.deg2rad(15)),
                ):
                    changes = steps[max(0, prefix - int(kind == "acceleration")) :]
                    if len(changes) and changes.max() > max(
                        floor, 5 * np.median(changes)
                    ):
                        self.emit("discontinuity", tick, j, kind, float(changes.max()))
                        hit = False
        try:
            root = Path(
                os.environ.get("ASTRAPI_TRAJECTORIES", "logs/anchor_trajectories")
            )
            root.mkdir(parents=True, exist_ok=True)
            name = f"{time.time_ns()}-{tick}-{h}.npz"
            np.savez(
                root / name,
                baseline=native,
                raw_guided=raw,
                guided=actions,
                selected=actions if hit else native,
                state=state,
                prefix=prefix,
                slot=h,
                tick=tick,
                accepted=hit,
                offsets=[j for j, _ in target],
                goals=np.stack([g for _, g in target]),
            )
            self.emit("trajectories", tick, h, name)
        except OSError as exc:
            self.emit("trajectory_log_error", tick, str(exc))
        if hit:
            self.emit("decision", tick, "guided_chunk", h)
            result["anchor_slot"] = h
            self.sent = (tick, h)
            self.slot = 0
            return result
        self.emit("decision", tick, "pi_fallback", h)
        if h == 50:
            self.stream.finish(0)
            self.slot = 0
        return baseline
