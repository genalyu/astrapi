"""Run an episode adapter in pi, RTC-only, or asynchronous Astra+RTC mode."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import time
import uuid
import numpy as np

from astrapi.rolling import RollingPlanner
from astrapi.rtc import RTCQueue


def run_episode(adapter, config, task, index):
    mode = config["mode"]
    if mode not in ("pi", "rtc", "astra_rtc"):
        raise ValueError(f"Unknown mode {mode}")
    horizon, dim = config["horizon"], getattr(adapter, "window_action_dim", config["action_dim"])
    queue = RTCQueue(horizon, dim, config["stride"], 0 if mode == "pi" else config["delay"])
    planner = RollingPlanner(adapter.plan, horizon, dim) if mode == "astra_rtc" else None
    episode = uuid.uuid4().hex
    state, sensors = adapter.reset(task, index, config["seed"])
    sent = 0
    success = False
    anchors = 0
    start = time.monotonic()

    def dispatch(rows):
        nonlocal state, sensors, sent, success
        for row in rows:
            if success or getattr(adapter,"anchor_missed",False) or sent >= config["max_steps"]:
                break
            state, sensors, success = adapter.step(row)
            sent += 1

    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            while not success and not getattr(adapter,"anchor_missed",False) and sent < config["max_steps"]:
                prefix = queue.committed()
                meta = dict(episode=episode, observed_step=sent, committed=prefix)
                # The adapter returns independent observation snapshots.
                if planner:
                    future = worker.submit(planner.window, adapter, state, sensors, meta)
                else:
                    future = worker.submit(adapter.window, state, sensors, {}, prefix)
                dispatch(prefix)
                result = future.result()
                if success or getattr(adapter,"anchor_missed",False) or sent >= config["max_steps"]:
                    break
                if planner:
                    if result["guide"]["status"] == "done":
                        break
                    reply = result
                    anchors += len(reply["anchor_steps"])
                else:
                    reply = dict(observed_step=queue.step, window=result, last_step=config["max_steps"])
                if planner and hasattr(adapter,"set_execution_targets"):
                    adapter.set_execution_targets(reply["target_poses"])
                dispatch(queue.accept(reply))
    finally:
        if planner:
            planner.close()
    return dict(task=task, episode=index, mode=mode, seed=config["seed"], steps=sent,
                success=bool(success and not getattr(adapter,"anchor_missed",False)),
                **({"anchor_checks":adapter.anchor_checks} if planner and hasattr(adapter,"anchor_checks") else {}), anchors_in_windows=anchors, seconds=round(time.monotonic()-start, 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--mode", choices=["pi","rtc","astra_rtc"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.mode:
        config["mode"] = args.mode
    module, factory = config["adapter"].split(":")
    adapter = getattr(import_module(module), factory)(config)
    try:
        for task in config["tasks"]:
            first = config.get("initial_state_start", 0)
            if first < 0 or config.get("episodes", 1) < 1:
                raise ValueError("Expected nonnegative initial_state_start and positive episodes")
            for episode in range(first, first + config.get("episodes", 1)):
                row = json.dumps(run_episode(adapter, config, task, episode))
                print(row, flush=True)
                if args.output:
                    with args.output.open("a") as f:
                        f.write(row + "\n")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
