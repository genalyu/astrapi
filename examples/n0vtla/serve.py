"""Serve native N0 checkpoints and optional asynchronous Astra joint keyframes."""

import argparse
import base64
import io
import uuid

import numpy as np
from PIL import Image
from runtime import load_policy, serve
from astrapi.adapters.n0vtla import TactileJointPolicy
from astrapi.qwen import request
from astrapi.rolling import RollingPlanner


class EpisodePolicy:
    def __init__(self, backend, planner_name):
        self.backend = backend
        self.planner_name = planner_name
        self.planner = None
        self.reset()

    def reset(self, mode="n0"):
        if self.planner:
            self.planner.close()
            self.planner = None
        if mode == "astra_n0":
            if not self.planner_name:
                raise ValueError("Planner required for guided VTLA")
            self.planner = RollingPlanner(
                self.plan, self.backend.horizon, self.backend.action_dim
            )
        elif mode != "n0":
            raise ValueError("Unknown N0 policy mode")
        self.step = 0
        self.episode = uuid.uuid4().hex

    def plan(self, state, obs, meta, turn):
        d = self.backend.action_dim
        step = meta["observed_step"]
        images = []
        for view in obs["images"].values():
            buf = io.BytesIO()
            Image.fromarray(view).save(buf, format="JPEG")
            images.append(base64.b64encode(buf.getvalue()).decode())
        field = "pose" if d in (10, 20) else "joints"
        layout = (
            "world XYZ, first two rotation-matrix columns, gripper opening in meters"
            if field == "pose"
            else "seven joint angles (rad) then gripper opening (m)"
        )
        vector = dict(type="array", items=dict(type="number"), minItems=d, maxItems=d)
        item = dict(
            type="object",
            properties=dict(step=dict(type="integer"), **{field: vector}),
            required=["step", field],
            additionalProperties=False,
        )
        schema = dict(
            type="object",
            properties=dict(waypoints=dict(type="array", items=item)),
            required=["waypoints"],
            additionalProperties=False,
        )
        prompt = (
            f"Task: {obs['prompt']}. Absolute observation step {step}, state {state.tolist()}. "
            f"Each arm uses {layout}. "
            "Give increasing absolute step numbers and reachable absolute targets "
            f"through completion. First waypoint within {self.backend.horizon} steps. "
            "Use camera images and current state. Preserve left/right ordering."
        )
        result = request(
            self.planner_name, dict(prompt=prompt, schema=schema, images=images)
        )
        points = {}
        previous = step
        for entry in result["waypoints"]:
            row = np.asarray(entry[field], dtype=np.float32)
            idx = entry["step"]
            if (
                type(idx) is not int
                or idx <= previous
                or row.shape != (d,)
                or not np.isfinite(row).all()
            ):
                raise ValueError("Invalid joint waypoint")
            points[idx] = row
            previous = idx
        if not points:
            raise ValueError("Empty joint plan")
        print("astra", self.episode, turn, step, list(points), flush=True)
        return dict(status="move", source_step=step), points

    def infer(self, obs):
        if self.planner is None:
            return self.backend.infer(obs)
        result = self.planner.window(
            self.backend,
            obs["state"],
            obs,
            dict(episode=self.episode, observed_step=self.step, committed=[]),
        )
        self.step += self.backend.horizon
        return dict(actions=np.asarray(result["window"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        required=True,
        choices=[
            "sim_single_arm_tactile",
            "sim_dual_arm_tactile",
            "vtla_tactile_posttrain",
        ],
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--addr", default="tcp://127.0.0.1:5556")
    ap.add_argument("--planner", choices=["astra", "max", "qwen38"], default="astra")
    ap.add_argument("--arms", type=int, choices=(1, 2))
    ap.add_argument("--stats")
    args = ap.parse_args()
    native, dim, views = load_policy(args.ckpt, args.config, args.stats, args.arms)
    policy = EpisodePolicy(TactileJointPolicy(native, dim), args.planner)
    try:
        serve(policy, args.addr, views, dim)
    finally:
        if policy.planner:
            policy.planner.close()


if __name__ == "__main__":
    main()
