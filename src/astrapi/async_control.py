"""One real-time control loop and one planning lane per environment."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json, time, queue, threading
import numpy as np
from .adapters.pose_constraints import anchor_matches
from .pear_anchors import observation, world_route

CONTROL = "async-wall-v1"


class PlanningLane:
    """A terminal request may finish later. Its Future is never handed to a new episode."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="planner")
        self.last = None

    def idle(self):
        return self.last is None or self.last.done()

    def submit(self, plan, packet, number):
        if not self.idle():
            raise RuntimeError("Overlapping requests")

        rows = queue.SimpleQueue()
        stop = threading.Event()

        def receive(row):
            if stop.is_set():
                return False
            rows.put((time.monotonic(), row))
            return True

        def invoke():
            started = time.monotonic()
            result = (
                plan(packet, number, receive)
                if getattr(plan, "streaming", False)
                else plan(packet, number)
            )
            return result, started, time.monotonic()

        self.last = self.pool.submit(invoke)
        self.last.rows = rows
        self.last.stop = stop
        return self.last

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def matched_prefix(goals, states, reached):
    """Match in time order, including crossings between adjacent sensor readings."""
    from scipy.spatial.transform import Rotation

    points = np.array([s[:3] for s in states])
    index = 0
    for tick, current in enumerate(states):
        previous = states[max(0, tick - 1)]
        delta = current[:3] - previous[:3]
        length2 = delta @ delta
        earliest = 0.0
        for j in range(index, len(goals)):
            goal = goals[j]
            fraction = (
                np.clip((goal[:3] - previous[:3]) @ delta / length2, earliest, 1.0)
                if length2
                else 1.0
            )
            if reached(current, goal):
                fraction = 1.0
            elif length2 and 0 < fraction < 1:
                observed = previous + fraction * (current - previous)
                start = Rotation.from_rotvec(previous[3:6])
                relative = Rotation.from_rotvec(current[3:6]) * start.inv()
                observed[3:6] = (
                    Rotation.from_rotvec(fraction * relative.as_rotvec()) * start
                ).as_rotvec()
                if not reached(observed, goal):
                    continue
            else:
                continue
            if j > index:
                incoming = goal[:3] - goals[j - 1][:3]
                distance = np.linalg.norm(incoming)
                if distance < 1e-6 or tick == 0:
                    continue
                direction = incoming / distance
                # Require actual approach along the planned leg, over more than one noisy tick.
                offset = (points[: tick + 1] - goal[:3]) @ direction
                if (
                    offset.min() > -0.5 * distance
                    or offset[-1] - offset[max(0, tick - 5)] <= 0
                ):
                    continue
                # A return leg overlapping an earlier site needs evidence of the excursion.
                earlier = [states[0][:3]] + [g[:3] for g in goals[: j - 1]]
                if any(
                    np.linalg.norm(pt - goal[:3]) < 0.5 * distance for pt in earlier
                ):
                    pending = np.asarray([g[:3] for g in goals[index:j]])
                    excursion = max(distance, -np.min((pending - goal[:3]) @ direction))
                    if offset.min() > -0.9 * excursion:
                        continue
            earliest = fraction
            index = j + 1
    return index


def stale_origin(origin, current, rows, tolerance):
    """Reject a delayed stationary prefix but preserve a planned return trip."""
    if np.linalg.norm(current[:3] - origin[:3]) <= 2 * tolerance:
        return False
    offsets_cm = np.cumsum(np.asarray(rows, dtype=float)[:, :3], axis=0)
    return bool(np.all(np.linalg.norm(offsets_cm, axis=1) <= 100 * tolerance))


def expired_close_plan(goals, states, tolerance):
    """Detect a delayed approach-and-close plan after a measured close and departure."""
    if len(goals) < 2 or goals[-1][6] <= 0 or any(g[6] >= 0 for g in goals[:-1]):
        return False
    samples = np.asarray(states)
    gap = np.abs(samples[:, 6] - samples[:, 7])
    if len(gap) < 2:
        return False
    crossings = np.flatnonzero((gap[:-1] > 0.04) & (gap[1:] <= 0.04)) + 1
    distance = np.linalg.norm(samples[:, :3] - goals[-1][:3], axis=1)
    for tick in crossings:
        window = slice(max(0, tick - 5), tick + 1)
        if (
            gap[window][0] > 0.04
            and gap[tick:].max() < 0.06
            and distance[window].min() <= tolerance
            and distance[-1] - distance[tick] >= 3 * tolerance
        ):
            return True
    return False


def anchor_slots(remaining, committed=0, stride=5):
    return range((committed // stride + 1) * stride, min(50, remaining) + 1, stride)


def stream_status(
    goals,
    elapsed,
    skipped,
    rows,
    cfg,
    start,
    source,
    carrying,
    grasp_tick,
    executed,
    remaining,
):
    j = len(goals) - 1
    snapshot, state = elapsed[0], elapsed[-1]
    reason = "candidate"
    if skipped > j:
        reason = "passed"
    elif cfg.get("reject_origin_return") and stale_origin(
        snapshot,
        state,
        rows,
        cfg["position_tolerance_m"],
    ):
        reason = "stale_origin"
    elif expired_close_plan(goals, elapsed, cfg["position_tolerance_m"]):
        reason = "expired_close"
    elif carrying and source < grasp_tick and goals[j][6] < 0:
        reason = "stale_open"
    elif (
        start - source > 50
        and np.linalg.norm(state[:3] - snapshot[:3]) > 3 * cfg["position_tolerance_m"]
        and not executed
    ):
        reason = "stale_motion"
    elif remaining is not None and remaining < 5:
        reason = "no_window"
    return reason


def segment(adapter, state, sensors, target, remaining):
    import torch

    cfg = adapter.config
    adapter.retries = 0
    adapter.skipped = 0
    adapter.retry_s = 0.0
    if target is not None:
        cpu = torch.get_rng_state()
        gpu = torch.cuda.get_rng_state(adapter.device)
        for h in anchor_slots(remaining):
            # No clipped translation can exceed h times the OSC scale.
            if (
                np.linalg.norm(
                    np.maximum(
                        abs(target[:3] - state[:3]) - h * abs(adapter.scale[:3]), 0
                    )
                )
                > cfg["position_tolerance_m"] + 1e-6
            ):
                adapter.model.sample_noise(
                    (1, h, adapter.model.config.action_dim), adapter.device
                )
                adapter.skipped += 1
                continue
            t = time.monotonic()
            try:
                return adapter.window(state, sensors, target, h), True
            except ValueError as exc:
                adapter.retries += 1
                adapter.retry_s += time.monotonic() - t
                if str(exc) != "Policy missed constrained endpoint":
                    raise
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu, adapter.device)
    return adapter.window(state, sensors, None, cfg["horizon"])[: cfg["stride"]], False


def execute(adapter, task, index, seed, planner, lane, packet_for, tag):
    state, sensors = adapter.reset(task, index, seed)
    cfg = adapter.config
    hz = float(adapter.env.env.control_freq)
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid control frequency")
    period = 1 / hz
    limit = cfg["max_steps"]
    states = [state.copy()]
    turns = []
    history = []
    requests = []
    segments = []
    active = deque()
    pending = None
    stream_decision = None
    issued = None
    streaming = getattr(planner, "streaming", False)
    guided = hits = accepted = 0
    done = False
    began = time.monotonic()
    ticks = [began]
    deadline = began + period

    def emit(event, **fields):
        if tag:
            print(json.dumps(dict(tag=tag, event=event, **fields)), flush=True)

    def reached(s, g):
        return anchor_matches(s, g, cfg, measured=True)

    protocol = "stream-wall-v2" if streaming else CONTROL
    emit("start", hz=hz, control=protocol)
    while not done and adapter.tick < limit:
        start = adapter.tick
        if streaming and pending is not None:
            future, source, snapshot, base, packet, info = pending
            # Snapshot completion before draining so the final row cannot race closure.
            complete = future.done()
            while not future.rows.empty():
                arrived, chunk = future.rows.get_nowait()
                row = np.asarray(chunk["anchor"], dtype=float)
                if row.shape != (7,) or not np.isfinite(row).all():
                    raise ValueError("Bad anchor")
                if getattr(planner, "inference_only", False):
                    chunk = dict(chunk, ids=[], old=[], support=[])
                elif not chunk["ids"] or not (
                    len(chunk["ids"]) == len(chunk["old"]) == len(chunk["support"])
                ):
                    raise ValueError("Token mismatch")
                stream_decision["anchors"].append(chunk["anchor"])
                for key in ("ids", "support", "old"):
                    stream_decision[key].extend(chunk[key])
                goals = world_route(
                    snapshot, base, np.asarray(stream_decision["anchors"], dtype=float)
                )
                j = len(goals) - 1
                elapsed = states[source:]
                skipped = matched_prefix(goals, elapsed, reached)
                while active and active[0][2] < skipped:
                    active.popleft()
                reason = stream_status(
                    goals,
                    elapsed,
                    skipped,
                    stream_decision["anchors"],
                    cfg,
                    start,
                    source,
                    adapter.carrying,
                    adapter.grasp_tick,
                    stream_decision["executed_rows"],
                    limit - start,
                )
                if j == 0:
                    info.update(
                        reply_tick=int(
                            np.searchsorted(ticks, arrived, side="right") - 1
                        ),
                        boundary=start,
                        issued_s=issued - began,
                        reply_s=arrived - began,
                        latency_s=arrived - issued,
                        status=reason,
                    )
                    stream_decision["boundary"] = start
                info["rows"] = j + 1
                emit(
                    "anchor",
                    request=info["request"],
                    row=j,
                    source=source,
                    boundary=start,
                    arrival_s=arrived - began,
                    complete=complete,
                    status=reason,
                )
                if reason == "candidate":
                    active.append((stream_decision, info, j, goals[j]))
                    if not stream_decision["executed_rows"]:
                        info["status"] = "candidate"
            if complete:
                count, _, finished = future.result()
                if count != len(stream_decision["anchors"]):
                    raise ValueError("Missing streamed rows")
                info["complete_s"] = finished - began
                emit(
                    "stream_end",
                    request=info["request"],
                    rows=count,
                    t=finished - began,
                )
                pending = None
        elif pending is not None and pending[0].done():
            future, source, snapshot, base, packet, info = pending
            result, issued, finished = future.result()
            pending = None
            rows = np.asarray(result["anchors"], dtype=float)
            if (
                rows.ndim != 2
                or rows.shape[1] != 7
                or len(rows) == 0
                or not np.isfinite(rows).all()
            ):
                raise ValueError("Invalid complete route")
            goals = world_route(snapshot, base, rows)
            elapsed = states[source:]
            skipped = matched_prefix(goals, elapsed, reached)
            remaining = goals[skipped:]
            reason = "candidate"
            if not remaining:
                reason = "passed"
            elif expired_close_plan(goals, elapsed, cfg["position_tolerance_m"]):
                reason = "expired_close"
            elif (
                adapter.carrying and source < adapter.grasp_tick and remaining[0][6] < 0
            ):
                reason = "stale_open"
            elif (
                start - source > 50
                and np.linalg.norm(state[:3] - snapshot[:3])
                > 3 * cfg["position_tolerance_m"]
            ):
                reason = "stale_motion"
            elif limit - start < 5:
                reason = "no_window"
            info.update(
                reply_tick=int(np.searchsorted(ticks, finished, side="right") - 1),
                boundary=start,
                skipped=skipped,
                rows=len(rows),
                status=reason,
                issued_s=issued - began,
                reply_s=finished - began,
                latency_s=finished - issued,
            )
            emit("reply", **info)
            if reason == "candidate":
                active.clear()
                decision = dict(
                    packet=packet,
                    **result,
                    request=info["request"],
                    source=source,
                    boundary=start,
                    executed_rows=[],
                )
                active.extend(
                    (decision, info, j, goals[j]) for j in range(skipped, len(goals))
                )
        if (
            planner
            and pending is None
            and lane.idle()
            and limit - start >= 5
            and (not streaming or not active)
        ):
            source = start
            snapshot = state.copy()
            base = tuple(x.copy() for x in sensors["robot_base"])
            packet = packet_for(adapter, snapshot, sensors, history)
            info = dict(
                request=len(requests),
                source=source,
                status="pending",
                source_tcp=observation(snapshot, base),
            )
            requests.append(info)
            if streaming:
                stream_decision = dict(
                    packet=packet,
                    request=info["request"],
                    source=source,
                    executed_rows=[],
                    anchors=[],
                    ids=[],
                    support=[],
                    old=[],
                )
                issued = time.monotonic()
            pending = (
                lane.submit(planner, packet, info["request"]),
                source,
                snapshot,
                base,
                packet,
                info,
            )
            emit(
                "request",
                request=info["request"],
                source=source,
                t=time.monotonic() - began,
            )
        while active and reached(state, active[0][3]):
            active.popleft()
        # A queued row may become stale while an earlier segment executes.
        while streaming and active and cfg.get("reject_origin_return"):
            queued, rec, idx, _ = active[0]
            if not stale_origin(
                states[queued["source"]],
                state,
                queued["anchors"][: idx + 1],
                cfg["position_tolerance_m"],
            ):
                break
            active.popleft()
            if not queued["executed_rows"]:
                rec["status"] = "stale_origin"
        target = None
        if active:
            decision, record, j, target = active.popleft()
            if (
                adapter.carrying
                and decision["source"] < adapter.grasp_tick
                and target[6] < 0
            ):
                active.clear()
                target = None
        before = time.monotonic()
        poses, used = segment(adapter, state, sensors, target, limit - start)
        pi_s = time.monotonic() - before
        render_start = adapter.render_s
        if target is not None and not used:
            if not decision["executed_rows"]:
                record["status"] = "rejected"
            active.clear()
        for k, pose in enumerate(poses):
            adapter.skip_rgb = k + 1 < len(poses)
            # Never fast-forward to make up for a slow policy or simulator step.
            wait = deadline - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            deadline = time.monotonic() + period
            state, sensors, done = adapter.step(pose)
            ticks.append(time.monotonic())
            states.append(state.copy())
            adapter.update_grasp(state)
            if done or adapter.tick >= limit:
                break
        count = adapter.tick - start
        seg = dict(
            pi_s=pi_s,
            retries=adapter.retries,
            skipped=adapter.skipped,
            retry_s=adapter.retry_s,
            render_s=adapter.render_s - render_start,
            start=start,
            end=adapter.tick,
            t=ticks[-1] - began,
            guided=used,
        )
        if used:
            if not decision["executed_rows"]:
                turns.append(decision)
            decision["executed_rows"].append(j)
            record["status"] = "applied"
            seg.update(request=decision["request"], row=j, world=target.tolist())
            guided += count
            accepted += 1
            hits += int(count == len(poses) and reached(state, target))
        history.append(
            [
                start,
                decision["anchors"][j] if target is not None else None,
                count if used else 0,
                count,
                observation(state, sensors["robot_base"]),
            ]
        )
        segments.append(seg)
        emit("segment", **seg)
    if pending is not None:
        if streaming:
            pending[0].stop.set()
        if pending[-1]["status"] != "applied":
            pending[-1]["status"] = "terminal_unused"
        else:
            pending[-1]["unused_tail"] = True
    for item in requests:
        if item["status"] == "candidate":
            item["status"] = "not_executed"
    duration = ticks[-1] - began
    emit(
        "end",
        steps=adapter.tick,
        success=bool(done),
        seconds=duration,
        trained_turns=len(turns),
        terminal_unused=pending is not None,
    )
    return dict(
        control=protocol,
        success=bool(done),
        steps=adapter.tick,
        limit=limit,
        guided=guided,
        accepted=accepted,
        hits=hits,
        turns=turns,
        history=history,
        requests=requests,
        segments=segments,
        control_hz=hz,
        control_s=duration,
        tick_times=[t - began for t in ticks],
    )
