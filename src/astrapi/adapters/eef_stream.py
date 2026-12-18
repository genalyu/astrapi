"""Streaming dual-arm PEAR planning. Each arm has its own base frame."""

import os
import base64
import io
import json
import re
import queue
import time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from ..async_control import PlanningLane, matched_prefix

from .pose_constraints import error

BASE = (np.zeros(3), np.eye(3))
CFG = dict(
    position_tolerance_m=0.035, orientation_tolerance_deg=15, gap_tolerance_m=0.005
)
ARMS = {"left": 0, "right": 10}


def pose(x, j):
    a, b = x[j + 3 : j + 6], x[j + 6 : j + 9]
    R = Rotation.from_matrix(np.column_stack((a, b, np.cross(a, b))))
    return np.r_[x[j : j + 3], R.as_rotvec(), x[j + 9], 0.0]


def tcp_si(state):
    rpy = Rotation.from_rotvec(state[3:6]).as_euler("xyz")
    return np.r_[state[:3], rpy, abs(state[6] - state[7])].round(6).tolist()


def measured(x):
    return {arm: tcp_si(pose(x, j)) for arm, j in ARMS.items() if j < len(x)}


def eef_route(state, rows):
    """Compose SI deltas in the physical arm base. Accumulate the physical opening, including holds."""
    origin = np.r_[state[:3], Rotation.from_rotvec(state[3:6]).as_euler("xyz")]
    targets = origin + np.cumsum(rows[:, :6], axis=0)
    if not np.isfinite(targets).all():
        raise ValueError("nonfinite target")
    rot = Rotation.from_euler("xyz", targets[:, 3:]).as_rotvec()
    gap = state[6] + np.cumsum(rows[:, 6])
    return list(np.column_stack((targets[:, :3], rot, np.maximum(gap, 0.0))))


def expert_trajectory(samples, *, source_unit):
    """Encode timestamped absolute TCP pairs. Explicit units prevent double conversion."""
    scale = {"cm": 0.01, "m": 1.0}[source_unit]

    def convert(v):
        a = np.array(v, dtype=float, copy=True)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("invalid expert TCP")
        a[[0, 1, 2, 6]] *= scale
        return a.round(6).tolist()

    return json.dumps(
        [[t, convert(left), convert(right)] for t, left, right in samples],
        separators=(",", ":"),
    )


def reached(x, g):
    diff = error(g, x)
    return bool(
        np.linalg.norm(diff[:3]) <= CFG["position_tolerance_m"]
        and np.linalg.norm(diff[3:]) <= np.deg2rad(CFG["orientation_tolerance_deg"])
        and abs(x[6] - g[6]) <= CFG["gap_tolerance_m"]
    )


def progress_index(goals, trace):
    """Require ordered width transitions before skipping approach/release poses."""
    samples = np.asarray(trace)
    widths = np.r_[trace[0][6], [g[6] for g in goals]]
    tol = CFG["gap_tolerance_m"]

    def phase(first, last, start, end):
        cursor = start
        previous = widths[first]
        for i in range(first, last):
            delta = widths[i + 1] - previous
            if abs(delta) <= tol:
                continue
            # A skipped event needs an actual crossing near the planned site.
            # A closed gripper alone is not evidence of object contact.
            segment = samples[cursor : end + 1]
            direction = np.sign(delta)
            cross = (segment[:, 6] - previous) * direction
            near = (
                np.linalg.norm(segment[:, :3] - goals[i][:3], axis=1)
                <= 2 * CFG["position_tolerance_m"]
            )
            hits = np.flatnonzero(
                near
                & (cross >= max(abs(delta) - tol, abs(delta) * 0.5))
                & (np.minimum.accumulate(cross) <= min(tol, abs(delta) * 0.25))
            )
            if not hits.size:
                return False
            cursor += int(hits[0])
            previous = widths[i + 1]
        return True

    index = matched_prefix(goals, trace, reached, allow_skip=phase)
    # If a measured width transition occurred near an approach, do not
    # command a return after departure just because pose and gap peaked
    # on different samples. Require the full ordered event history.
    for i in range(index, len(goals)):
        change = widths[i + 1] - widths[i]
        if abs(change) < 1e-7:
            continue
        distance = np.linalg.norm(samples[:, :3] - goals[i][:3], axis=1)
        if distance[-1] <= 3 * CFG["position_tolerance_m"]:
            continue
        if abs(change) > tol and phase(0, i + 1, 0, len(trace) - 1):
            index = i + 1
            continue
        # A tiny continuation of a grasp can miss width tolerance under load.
        # Require a pose visit, a real closing/opening stroke and the opposite
        # event afterwards. Never infer that an object was grasped.
        if not i or abs(change) > tol:
            continue
        direction = np.sign(change)
        first = i
        while first and (widths[first] - widths[first - 1]) * direction > 0:
            first -= 1
        if abs(widths[i + 1] - widths[first]) <= 2 * tol:
            continue
        for t in np.flatnonzero(distance <= CFG["position_tolerance_m"]):
            if np.linalg.norm(error(goals[i], samples[t])[3:]) > np.deg2rad(
                CFG["orientation_tolerance_deg"]
            ):
                continue
            if (samples[t, 6] - widths[first]) * direction <= 2 * tol:
                continue
            if not phase(0, i, 0, t):
                continue
            if np.max((samples[t, 6] - samples[t:, 6]) * direction) > 2 * tol:
                index = i + 1
                break
    return index


def normalize(row):
    if isinstance(row, list) and len(row) == 8 and isinstance(row[0], str):
        row = {row[0]: row[1:]}
    if not isinstance(row, dict) or not row.keys() <= ARMS.keys():
        raise ValueError("unknown arm")
    out = {}
    for arm, v in row.items():
        if v is None:
            continue
        if (
            not isinstance(v, list)
            or len(v) != 7
            or not all(type(x) in (float, int) and np.isfinite(x) for x in v)
        ):
            raise ValueError("invalid EEF delta")
        out[arm] = v
    return out


def options(width, config=None):
    config = config or {}
    if width not in (10, 20):
        raise ValueError("unknown physical EEF width")
    mode = config.get("arms", os.getenv("ASTRAPI_ARMS", "auto"))
    if mode == "auto":
        mode = "dual" if width == 20 else "single"
    if mode == "single":
        mode = "left"
    if mode not in ("left", "right", "dual") or (width == 10 and mode != "left"):
        raise ValueError("arm selection incompatible with physical EEF dimension")
    sequential = str(
        config.get("sequential", os.getenv("ASTRAPI_SEQUENTIAL", "0"))
    ).lower()
    if sequential not in ("0", "1", "true", "false", "off", "on"):
        raise ValueError("invalid ASTRAPI_SEQUENTIAL")
    return mode, sequential in ("1", "true", "on")


def instructions(mode, sequential):
    task = (
        "Complete one remaining subtask at a time before starting the next, through task completion."
        if sequential
        else "Plan the whole remaining task through completion. Overlap independent subtasks whenever appropriate."
    )
    arms = (
        'Plan both arms on one shared timeline. Preserve demonstrated division of labor and coordination when applicable. Every row MUST include both left and right for the SAME instant. Interleave the two trajectories in time, never concatenate separate arm plans. Coordinate simultaneous movement as in the demonstration. For a stationary arm output [0,0,0,0,0,0,0] to hold its last target. Only use explicit null when that arm should be unconstrained. Example shape {"anchors":[{"left":[dx,dy,dz,dr,dp,dyaw,dwidth],"right":[dx,dy,dz,dr,dp,dyaw,dwidth]}]}.'
        if mode == "dual"
        else "Only use the "
        + mode
        + ' arm. Shape {"anchors":[{"'
        + mode
        + '":[dx,dy,dz,dr,dp,dyaw,dwidth]}]}.'
    )
    return (
        task
        + " "
        + arms
        + " Each row is a synchronous waypoint. Use finite numeric deltas. At least one active arm per row."
    )


def parse(chunks, receive):
    """Emit complete inner rows without waiting for the JSON envelope."""
    buf = ""
    cursor = None
    count = 0
    for piece in chunks:
        buf += piece
        if cursor is None:
            m = re.search(r'"anchors"\s*:\s*\[', buf)
            if buf.lstrip().startswith("["):
                cursor = buf.index("[") + 1
            elif m:
                cursor = m.end()
            else:
                continue
        while True:
            tail = buf[cursor:].lstrip()
            if count and tail.startswith(","):
                tail = tail[1:].lstrip()
            if not tail.startswith(("[", "{")):
                break
            try:
                row, end = json.JSONDecoder().raw_decode(tail)
            except json.JSONDecodeError:
                break
            group = normalize(row)
            if not group:
                raise ValueError("empty anchor")
            if not receive(row):
                return count
            count += 1
            cursor = len(buf) - len(tail) + end
    doc = json.loads(buf)
    rows = doc.get("anchors") if isinstance(doc, dict) else doc
    if not count or not isinstance(rows, list) or len(rows) != count:
        raise ValueError("incomplete plan")
    return count


class DashPlanner:
    streaming = True

    def __init__(self, key, model="qwen4-max"):
        self.key = key
        self.model = model

    def __call__(self, packet, number, receive):
        import requests

        prompt = f"""Task: {packet["task"]}. {packet.get("views", "External, left and right wrist RGB.")} Tick {packet["tick"]}. Measured TCP per arm in its own fixed base [x,y,z,roll,pitch,yaw,width]: {packet["tcp"]}. All XYZ and gripper widths, including deltas, are METRES. All angles are radians. A 5 centimetre move is 0.05. Return JSON only. {instructions(*packet["planning"])} First delta per arm is from its measured state, each subsequent delta from that arm's preceding target. Add translation in base axes and fixed-axis RPY (Rz Ry Rx). Positive width change opens, negative closes, zero holds. Preserve grasp through transport. History [start tick,row,planned endpoint step,actual published steps,measured TCP]: {json.dumps(packet["history"])}"""
        content = list(getattr(self, "expert_prefix", ())) + [
            dict(type="text", text=prompt)
        ]
        for image in packet["rgb"]:
            b = io.BytesIO()
            Image.fromarray(image).save(b, "JPEG", quality=90)
            content.append(
                dict(
                    type="image_url",
                    image_url=dict(
                        url="data:image/jpeg;base64,"
                        + base64.b64encode(b.getvalue()).decode()
                    ),
                )
            )
        with requests.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers={"Authorization": "Bearer " + self.key},
            json=dict(
                model=self.model,
                messages=[dict(role="user", content=content)],
                stream=True,
                enable_thinking=False,
                response_format=dict(type="json_object"),
            ),
            stream=True,
            timeout=45,
        ) as resp:
            resp.raise_for_status()

            def pieces():
                for line in resp.iter_lines(chunk_size=1):
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == b"[DONE]":
                        break
                    for c in json.loads(raw).get("choices", []):
                        yield c["delta"].get("content") or ""

            def checked(row):
                mode = packet["planning"][0]
                if mode == "dual" and (
                    not isinstance(row, dict) or set(row) != set(ARMS)
                ):
                    raise ValueError("both arm keys required")
                if mode != "dual" and set(normalize(row)) != {mode}:
                    raise ValueError("inactive arm")
                return receive(row)

            return parse(pieces(), checked)


class Stream:
    def __init__(self, planner, emit):
        self.lane = PlanningLane()
        self.planner = planner
        self.emit = emit
        self.future = None
        self.reset()

    def reset(self):
        if self.future:
            self.future.stop.set()
        self.future = None
        self.history = []
        self.last = -1
        self.pending = None
        self.number = 0

        self.plan = None
        self.incoming = None
        self.selected = None
        self.failures = 0

    def progress(self, plan):
        for arm, rows in plan["rows"].items():
            if not rows:
                continue
            trace = [pose(x, ARMS[arm]) for x in plan["trace"]]
            goals = eef_route(trace[0], np.array(rows))
            skip = progress_index(goals, trace)
            for group in plan["queue"]:
                if arm not in group:
                    continue
                i, g = group[arm]
                if i < skip:
                    self.emit("passed", plan["number"], arm, i + 1)
                    del group[arm]
        plan["queue"][:] = [g for g in plan["queue"] if g]

    def next(self, tick, state, samples, packet, config=None):
        mode, seq = options(len(state), config)
        if self.pending:
            start, row, h = self.pending
            self.history.append([start, row, h, tick - start, measured(state)])
            self.pending = None
        plans = {id(p): p for p in (self.plan, self.incoming) if p is not None}
        for plan in plans.values():
            plan["trace"].extend(
                np.asarray(x, float) for n, x in samples if self.last < n <= tick
            )
            plan["trace"].append(state)
        self.last = tick
        if self.future:
            done = self.future.done()
            plan = self.incoming
            while True:
                try:
                    arrival, row = self.future.rows.get_nowait()
                except queue.Empty:
                    break
                plan["index"] += 1
                group = {}
                for arm, v in normalize(row).items():
                    if mode != "dual" and mode != arm:
                        continue
                    rows = plan["rows"][arm]
                    rows.append(v)
                    elapsed = [pose(x, ARMS[arm]) for x in plan["trace"]]
                    goals = eef_route(elapsed[0], np.array(rows))
                    skip = progress_index(goals, elapsed)
                    status = "passed" if skip == len(goals) else "candidate"
                    self.emit(
                        "row",
                        plan["number"],
                        tick,
                        plan["source"],
                        [arm, *v],
                        status,
                        arrival - plan["started"],
                        plan["index"],
                    )
                    if status == "candidate":
                        group[arm] = (len(rows) - 1, goals[-1])
                if group and not self.future.stop.is_set():
                    plan["queue"].append(group)
                    self.plan = plan
            if done:
                try:
                    self.emit("complete", plan["number"], self.future.result()[0])
                except Exception as exc:
                    self.emit("planner_error", type(exc).__name__)
                self.future = self.incoming = None
        if self.plan:
            self.progress(self.plan)
        active = self.plan["queue"] if self.plan else []
        if not self.future and self.lane.idle() and len(active) <= 1:
            self.number += 1
            self.incoming = dict(
                number=self.number,
                source=tick,
                started=time.monotonic(),
                trace=[state],
                rows={arm: [] for arm in ARMS},
                queue=[],
                index=0,
            )
            data = dict(
                packet(),
                tick=tick,
                tcp=measured(state),
                history=list(self.history),
                planning=(mode, seq),
            )
            self.future = self.lane.submit(self.planner, data, self.number)
            self.emit("submit", self.number, tick, mode, seq)
        if not active:
            return None
        # Never pull a later arm through a null or an explicit synchronization barrier.
        group = active[0]
        selected = {arm: (group, i, g) for arm, (i, g) in group.items()}
        self.selected = selected
        self.row = {a: self.plan["rows"][a][i] for a, (_, i, g) in selected.items()}
        self.emit("attempt", self.plan["number"], tick, self.row)
        return tuple((ARMS[a], g) for a, (_, i, g) in selected.items())

    def finish(self, h):
        if h:
            for a, (group, i, g) in self.selected.items():
                group.pop(a, None)
            self.pending = (self.last, self.row, h)
            self.failures = 0
        else:
            self.failures += 1
            if self.failures >= 2:
                self.failures = 0
                self.plan = None
                if self.future:
                    self.future.stop.set()
                self.emit("replan", self.last)
        self.emit("guided" if h else "rejected", self.last, self.row, h)
