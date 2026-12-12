"""Synchronous anchor planning with frozen LIBERO pi0.5."""

import argparse, base64, io, json, os
import numpy as np
from PIL import Image
from .pear_anchors import observation, world_route


def settings():
    return dict(
        libero_root=os.environ["LIBERO_ROOT"],
        checkpoint=os.environ["ASTRAPI_CHECKPOINT"],
        suite="libero_goal",
        max_steps=300,
        horizon=10,
        stride=5,
        discrete_state_input=False,
        position_tolerance_m=0.035,
        orientation_tolerance_deg=15,
        anchor_position_tolerance_m=0.035,
        anchor_orientation_tolerance_deg=10,
        anchor_guidance_gain=0.5,
    )


def encode(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def packet_for(adapter, state, sensors, history):
    measured = observation(state, sensors["robot_base"])
    prompt = (
        f"Task: {adapter.prompt}. External and wrist RGB. Tick {adapter.tick}. "
        f"Measured base-frame TCP [x,y,z,roll,pitch,yaw,width] {measured}. "
        "Lengths in cm, angles in radians. TCP is wrist center above fingertips. "
        "Plan ordered future TCP key poses from this state through completion. "
        'Return only {"anchors":[[dx,dy,dz,droll,dpitch,dyaw,dwidth],...]}. '
        "At least one row. First delta is from measured state, each next from previous target. "
        "Add position in base axes and fixed-axis RPY components (Rz Ry Rx). "
        "Positive width change opens, negative closes, zero holds. Preserve a grasp through transport. "
        "History [start tick, requested delta, guided steps, total executed steps, actual TCP]: "
        + json.dumps(history, separators=(",", ":"))
    )
    row = dict(type="array", items=dict(type="number"), minItems=7, maxItems=7)
    schema = dict(
        type="object",
        properties=dict(anchors=dict(type="array", items=row, minItems=1)),
        required=["anchors"],
        additionalProperties=False,
    )
    return dict(
        prompt=prompt,
        images=[
            encode(sensors[k]) for k in ("observation/image", "observation/wrist_image")
        ],
        schema=schema,
    )


def run_episode(adapter, task, index, seed, planner):
    import torch
    from .adapters.pose_constraints import anchor_matches

    cfg = adapter.config
    state, sensors = adapter.reset(task, index, seed)
    done = False
    turns = []
    history = []
    guided = hits = accepted = 0
    while not done and adapter.tick < cfg["max_steps"]:
        if planner:
            packet = packet_for(adapter, state, sensors, history)
            result = planner(packet, len(turns))
            rows = np.asarray(result["anchors"], dtype=float)
            if (
                rows.ndim != 2
                or rows.shape[1] != 7
                or len(rows) == 0
                or not np.isfinite(rows).all()
            ):
                raise ValueError("Expected a nonempty finite N x 7 route")
            goals = world_route(state, sensors["robot_base"], rows)
            turns.append(dict(packet=packet, **result))
        else:
            rows = goals = [None]
        for delta, goal in zip(rows, goals, strict=True):
            start = adapter.tick
            if goal is not None:
                cpu = torch.get_rng_state()
                gpu = torch.cuda.get_rng_state(adapter.device)
            for h in (
                range(5, min(50, cfg["max_steps"] - start) + 1, 5)
                if goal is not None
                else ()
            ):
                try:
                    poses = adapter.window(state, sensors, goal, h)
                except ValueError as exc:
                    if str(exc) != "Policy missed constrained endpoint":
                        raise
                    continue
                accepted += 1
                break
            else:
                if goal is not None:
                    torch.set_rng_state(cpu)
                    torch.cuda.set_rng_state(gpu, adapter.device)
                goal = None
                poses = adapter.window(state, sensors, None, cfg["horizon"])
                h = cfg["stride"]
            for pose in poses[:h]:
                state, sensors, done = adapter.step(pose)
                if done or adapter.tick >= cfg["max_steps"]:
                    break
            count = adapter.tick - start
            if goal is not None:
                guided += count
                hits += int(
                    count == h and anchor_matches(state, goal, cfg, measured=True)
                )
            if planner:
                history.append(
                    [
                        start,
                        delta.tolist(),
                        count if goal is not None else 0,
                        count,
                        observation(state, sensors["robot_base"]),
                    ]
                )
            if done or adapter.tick >= cfg["max_steps"] or goal is None:
                break
    return dict(
        success=bool(done),
        steps=adapter.tick,
        limit=cfg["max_steps"],
        guided=guided,
        accepted=accepted,
        hits=hits,
        turns=turns,
        history=history,
    )


def main():
    from .adapters.libero import LiberoAdapter
    from .qwen import request

    p = argparse.ArgumentParser()
    p.add_argument("--planner", choices=["astra", "max", "qwen38", "pi"], required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    adapter = LiberoAdapter(settings())
    try:
        planner = (
            None
            if args.planner == "pi"
            else lambda packet, _: request(args.planner, packet)
        )
        result = run_episode(adapter, args.task, args.index, args.seed, planner)
        del result["turns"]
        print(json.dumps(result))
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
