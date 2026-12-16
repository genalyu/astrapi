"""Streaming dual-arm PEAR planning. Each arm has its own base frame."""

import base64
import io
import json
import re
import queue
import time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from ..async_control import PlanningLane, matched_prefix, stream_status, stale_origin
from ..pear_anchors import world_route, observation
from .pose_constraints import anchor_matches

BASE = (np.zeros(3), np.eye(3))
CFG = dict(
    position_tolerance_m=0.035, orientation_tolerance_deg=15, reject_origin_return=True
)
ARMS = {"left": 0, "right": 10}


def pose(x, j):
    a, b = x[j + 3 : j + 6], x[j + 6 : j + 9]
    R = Rotation.from_matrix(np.column_stack((a, b, np.cross(a, b))))
    return np.r_[x[j : j + 3], R.as_rotvec(), x[j + 9], 0.0]


def measured(x):
    return {arm: observation(pose(x, j), BASE) for arm, j in ARMS.items()}


def reached(x, g):
    return anchor_matches(x, g, CFG, measured=True)


def parse(chunks, receive):
    """Emit complete inner rows without waiting for the JSON envelope."""
    buf = ""
    cursor = None
    count = 0
    for piece in chunks:
        buf += piece
        if cursor is None:
            m = re.search(r'"anchors"\s*:\s*\[', buf)
            if not m:
                continue
            cursor = m.end()
        while True:
            tail = buf[cursor:].lstrip()
            if count and tail.startswith(","):
                tail = tail[1:].lstrip()
            if not tail.startswith("["):
                break
            try:
                row, end = json.JSONDecoder().raw_decode(tail)
            except json.JSONDecodeError:
                break
            if (
                len(row) != 8
                or row[0] not in ARMS
                or not all(type(v) in (int, float) and np.isfinite(v) for v in row[1:])
            ):
                raise ValueError("invalid dual-arm row")
            if not receive(row):
                return count
            count += 1
            cursor = len(buf) - len(tail) + end
    if not count or len(json.loads(buf)["anchors"]) != count:
        raise ValueError("incomplete plan")
    return count


class DashPlanner:
    streaming = True

    def __init__(self, key, model="qwen4-max"):
        self.key = key
        self.model = model

    def __call__(self, packet, number, receive):
        import requests

        prompt = f"""Task: {packet["task"]}. Place mature red clusters in the blue basket. External, left and right wrist RGB. Tick {packet["tick"]}. Measured TCP per arm in its own fixed base [x,y,z,roll,pitch,yaw,width]: {packet["tcp"]}. Lengths cm, angles radians. Plan ordered future TCP key poses through completion. Return JSON only {{"anchors":[["left",dx,dy,dz,droll,dpitch,dyaw,dwidth],...]}}. At least one row. Use "left" or "right". First delta per arm is from its measured state, each subsequent delta from that arm's preceding target. Add translation in base axes and fixed-axis RPY (Rz Ry Rx). Positive width change opens, negative closes, zero holds. Preserve grasp through transport. History [start tick,row,planned endpoint step,actual published steps,measured TCP]: {json.dumps(packet["history"])}"""
        content = [dict(type="text", text=prompt)]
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

            return parse(pieces(), receive)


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
        self.active = []
        self.last = -1
        self.pending = None
        self.number = 0

    def next(self, tick, state, samples, packet, grasp=None):
        if self.pending:
            start, row, h = self.pending
            self.history.append([start, row, h, tick - start, measured(state)])
            self.pending = None
        if self.future or self.active:
            self.trace.extend(
                np.asarray(x, float) for n, x in samples if self.last < n <= tick
            )
            self.trace.append(state)
        self.last = tick
        if self.future:
            done = self.future.done()
            while True:
                try:
                    arrival, row = self.future.rows.get_nowait()
                except queue.Empty:
                    break
                arm = row[0]
                j = ARMS[arm]
                rows = self.rows[arm]
                rows.append(row[1:])
                elapsed = [pose(x, j) for x in self.trace]
                goals = world_route(elapsed[0], BASE, np.array(rows))
                skip = matched_prefix(goals, elapsed, reached)
                self.active = [a for a in self.active if a[0][0] != arm or a[1] >= skip]
                carrying, when = (grasp or {}).get(arm, (False, None))
                status = stream_status(
                    goals,
                    elapsed,
                    skip,
                    rows,
                    CFG,
                    tick,
                    self.source,
                    carrying,
                    when,
                    self.used,
                    None,
                )
                self.emit(
                    "row",
                    self.number,
                    tick,
                    self.source,
                    row,
                    status,
                    arrival - self.started,
                )
                if status == "candidate":
                    self.active.append((row, len(rows) - 1, goals[-1]))
            if done:
                try:
                    self.emit("complete", self.number, self.future.result()[0])
                except Exception as exc:
                    self.emit("planner_error", type(exc).__name__)
                self.future = None
        while self.active:
            row, i, g = self.active[0]
            arm = row[0]
            j = ARMS[arm]
            now = pose(state, j)
            carrying, when = (grasp or {}).get(arm, (False, None))
            if carrying and self.source < when and g[6] < 0:
                self.active.clear()
                self.emit("stale_open", arm)
                break
            if not reached(now, g) and not stale_origin(
                pose(self.trace[0], j), now, self.rows[arm][: i + 1], 0.035
            ):
                return j, g
            self.active.pop(0)
            self.emit("queue_skip", row)
        if not self.future and self.lane.idle():
            self.number += 1
            self.source = tick
            self.trace = [state]
            self.rows = {arm: [] for arm in ARMS}
            self.used = False
            self.started = time.monotonic()
            p = dict(
                packet(), tick=tick, tcp=measured(state), history=list(self.history)
            )
            self.future = self.lane.submit(self.planner, p, self.number)
            self.emit("submit", self.number, tick)
        return None

    def finish(self, h):
        row, _, _ = self.active.pop(0)
        if h:
            self.used = True
            self.pending = (self.last, row, h)
        else:
            self.active.clear()
        self.emit("guided" if h else "rejected", self.last, row, h)
