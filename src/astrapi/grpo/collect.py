"""Complete, versioned episode groups. Existing lanes can be replayed after trainer restart."""

from concurrent.futures import ThreadPoolExecutor
import json, os, time
from pathlib import Path
from . import rpc
from ..mode import stream_anchors


def episode(root, group, step, lane, slot=0):
    task = (group + 2) % 10
    index = (group // 10) % 50
    seed = 7 + group // 10
    path = Path(root) / f"group-{group}-v{step}"
    path.mkdir(parents=True, exist_ok=True)
    dest = path / f"{lane}.json"
    if not dest.exists():
        for attempt in range(120):
            try:
                if group == 0:
                    rpc.call(
                        os.environ["ROLLOUT_HOST"],
                        24700 + lane % int(os.getenv("ROLLOUT_REPLICAS", "4")),
                        step=step,
                    )
                out = rpc.call(
                    os.environ["SIM_HOST"],
                    24800 + lane + 8 * slot,
                    step=step,
                    group=group,
                    task=task,
                    index=index,
                    seed=seed,
                )
                break
            except ConnectionRefusedError:
                if attempt == 119:
                    raise
                time.sleep(5)
        if not (out["success"] or out["steps"] == out["limit"]):
            raise RuntimeError("Incomplete episode")
        out.update(
            slot=slot,
            task=task,
            index=index,
            seed=seed,
            lane=lane,
            step=step,
            group=group,
        )
        out["reward"] = float(out["success"]) * (1 - 0.2 * out["steps"] / out["limit"])
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")))
        temp.replace(dest)
    result = json.loads(dest.read_text())
    if result.get("slot", 0) != slot or result.get("control") != (
        "stream-wall-v2" if stream_anchors() else "async-wall-v1"
    ):
        raise RuntimeError("Mixed execution protocols")
    applied = {s["request"] for s in result["segments"] if s["guided"]}
    if applied != {t["request"] for t in result["turns"]}:
        raise RuntimeError("Trajectory mismatch")
    assert (
        result["task"],
        result["index"],
        result["seed"],
        result["lane"],
        result["step"],
        result["group"],
    ) == (task, index, seed, lane, step, group)
    print(
        "episode",
        group,
        lane,
        result["success"],
        result["steps"],
        len(result["turns"]),
        flush=True,
    )
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(lambda rank: episode(os.environ["RUN_DIR"], 0, 0, rank), range(8))
        )
