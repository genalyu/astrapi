"""Asynchronous anchor planning with frozen LIBERO pi0.5."""

import argparse, base64, io, json, os
import numpy as np
from PIL import Image
from .pear_anchors import observation
from .mode import stream_anchors


def settings():
    return dict(
        stream_anchors=stream_anchors(),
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


def run_episode(adapter, task, index, seed, planner, *, lane=None, tag=None):
    from .async_control import PlanningLane, execute

    worker = lane or PlanningLane()
    try:
        return execute(adapter, task, index, seed, planner, worker, packet_for, tag)
    finally:
        if lane is None:
            worker.close()


def main():
    from .adapters.libero import LiberoAdapter
    from .qwen import request

    p = argparse.ArgumentParser()
    p.add_argument("--planner", choices=["astra", "max", "qwen38", "pi"], required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--stream-anchors",
        action=argparse.BooleanOptionalAction,
        default=stream_anchors(),
    )
    p.add_argument(
        "--reject-origin-return",
        action="store_true",
        help="Skip stale streaming prefixes confined to the original TCP position",
    )
    args = p.parse_args()
    adapter = LiberoAdapter(
        dict(
            settings(),
            stream_anchors=args.stream_anchors,
            reject_origin_return=args.reject_origin_return,
        )
    )
    try:

        def planner(packet, turn, on_row=None):
            return request(args.planner, packet, on_row=on_row)

        planner.streaming = args.stream_anchors and args.planner in ("max", "qwen38")
        planner.inference_only = True
        if args.planner == "pi":
            planner = None
        result = run_episode(adapter, args.task, args.index, args.seed, planner)
        del result["turns"]
        print(json.dumps(result))
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
