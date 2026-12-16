"""LIBERO OSC_POSE adapter for the 10-action pi0.5 LIBERO checkpoint."""

import dataclasses
import json
import os
from pathlib import Path
import sys
from astrapi.adapters.pose_constraints import OSCGuidance, error, anchor_matches
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from safetensors.torch import load_model

from astrapi import transforms as T
from astrapi.models.pi0_config import Pi0Config
from astrapi.models.tokenizer import PaligemmaTokenizer
from astrapi.models_pytorch.pi0_pytorch import PI0Pytorch
from astrapi.policies.libero_policy import LiberoInputs, LiberoOutputs
from astrapi.policies.policy import Policy
from astrapi.shared.normalize import load


class LiberoAdapter:
    def __init__(self, config):
        if config.get("libero_root"):
            source = (
                Path(os.path.expandvars(config["libero_root"])).expanduser().resolve()
            )
            package = source / "libero/libero"
            if not (package / "bddl_files").is_dir():
                raise ValueError(f"Expected LIBERO source checkout at {source}")
            sys.path.insert(0, str(source))
            if "LIBERO_CONFIG_PATH" not in os.environ:
                location = Path.home() / ".cache" / "astrapi" / "libero"
                location.mkdir(parents=True, exist_ok=True)
                # A checkout-specific config avoids changing the user's LIBERO defaults.
                import hashlib

                location = (
                    location / hashlib.sha256(str(source).encode()).hexdigest()[:16]
                )
                location.mkdir(exist_ok=True)
                (location / "config.yaml").write_text(
                    json.dumps(
                        dict(
                            benchmark_root=str(package),
                            bddl_files=str(package / "bddl_files"),
                            init_states=str(package / "init_files"),
                            assets=str(package / "assets"),
                            datasets=str(source / "datasets"),
                        )
                    )
                )
                os.environ["LIBERO_CONFIG_PATH"] = str(location)
        from libero.libero import benchmark

        self.config = config
        self.suite = benchmark.get_benchmark_dict()[config["suite"]]()
        self.env = None
        root = Path(os.path.expandvars(config["checkpoint"])).expanduser()
        self.device = config.get("device", "cuda:0")
        cfg = Pi0Config(
            pi05=True,
            action_horizon=config["horizon"],
            discrete_state_input=config.get("discrete_state_input", False),
            pytorch_compile_mode=None,
        )
        model = self.model = PI0Pytorch(cfg)
        load_model(model, str(root / "model.safetensors"), strict=True)
        model.eval().requires_grad_(False)
        stats = load(root)
        self.action_stats = stats["actions"]
        self.policy = Policy(
            model,
            is_pytorch=True,
            pytorch_device=self.device,
            transforms=[
                LiberoInputs(cfg.model_type),
                T.Normalize(stats, use_quantiles=True),
                T.ResizeImages(224, 224),
                T.TokenizePrompt(
                    PaligemmaTokenizer(
                        cfg.max_token_len, path=root / "tokenizer.model"
                    ),
                    discrete_state_input=cfg.discrete_state_input,
                ),
                T.PadStatesAndActions(32),
            ],
            output_transforms=[
                T.Unnormalize(stats, use_quantiles=True),
                LiberoOutputs(),
            ],
        )

    def reset(self, task_id, episode, seed, *, demo_state=None):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.close()
        task = self.suite.get_task(task_id)
        self.prompt = task.language
        bddl = (
            Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        )
        from .mesh_assets import in_memory_meshes

        with in_memory_meshes():
            self.env = OffScreenRenderEnv(
                bddl_file_name=str(bddl),
                camera_heights=256,
                camera_widths=256,
                controller="OSC_POSE",
                camera_depths=False,
                horizon=max(1000, self.config["max_steps"] + 11),
            )
            self.env.seed(seed)
            self.env.reset()
        if demo_state is not None:
            obs = self.env.set_init_state(demo_state.copy())
        else:
            # Upstream LIBERO init files contain NumPy arrays serialized with torch.
            states = (
                Path(get_libero_path("init_states"))
                / task.problem_folder
                / task.init_states_file
            )
            initial = torch.load(states, map_location="cpu", weights_only=False)[
                episode
            ]
            obs = self.env.set_init_state(initial)
            for _ in range(10):
                obs, _, _, _ = self.env.step([0.0] * 6 + [-1.0])
        torch.manual_seed(seed)
        ctrl = self.env.env.robots[0].controller
        ctrl.update(force=True)
        self.site_offset = Rotation.from_quat(
            obs["robot0_eef_quat"]
        ).inv() * Rotation.from_matrix(ctrl.ee_ori_mat)
        sim = self.env.env.sim
        import time

        self.render_s = 0.0
        self.skip_rgb = False
        render = sim.render
        frames = {}

        def timed_render(*args, **kwargs):
            key = kwargs.get("camera_name", str(args))
            if self.skip_rgb and key in frames:
                return frames[key]
            t = time.monotonic()
            frames[key] = render(*args, **kwargs)
            self.render_s += time.monotonic() - t
            return frames[key]

        sim.render = timed_render
        body = sim.model.body_name2id("robot0_base")
        self.robot_base = (
            sim.data.body_xpos[body].copy(),
            sim.data.body_xmat[body].reshape(3, 3).copy(),
        )
        self.tick = 0
        self.scale = np.asarray(ctrl.output_max) / np.asarray(ctrl.input_max)
        return self.pack(obs)

    def pack(self, obs):
        state = np.r_[
            obs["robot0_eef_pos"],
            Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
            obs["robot0_gripper_qpos"],
        ]
        sensors = {
            name: np.ascontiguousarray(obs[key][::-1, ::-1])
            for name, key in [
                ("observation/image", "agentview_image"),
                ("observation/wrist_image", "robot0_eye_in_hand_image"),
            ]
        }
        sensors["robot_base"] = self.robot_base
        sensors["observed_step"] = self.tick
        sensors["prompt"] = self.prompt
        return state, sensors

    def step(self, pose):
        ctrl = self.env.env.robots[0].controller
        ctrl.update(force=True)
        rot = Rotation.from_matrix(ctrl.ee_ori_mat) * self.site_offset.inv()
        actual = np.r_[ctrl.ee_pos, rot.as_rotvec()]
        command = np.r_[np.clip(error(pose, actual) / self.scale, -1, 1), pose[6]]
        obs, _, done, _ = self.env.step(command.tolist())
        self.tick += 1
        return *self.pack(obs), bool(done)

    def window(self, state, sensors, target, horizon):
        self.model.config = dataclasses.replace(
            self.model.config, action_horizon=horizon
        )
        obs = {k: v for k, v in sensors.items() if k != "robot_base"}
        obs["observation/state"] = state
        targets = (
            target
            if isinstance(target, dict)
            else ({horizon - 1: target} if target is not None else {})
        )
        if targets:
            obs["pose_guidance"] = OSCGuidance(
                state, self.scale, targets, self.action_stats
            )
            guide = obs["pose_guidance"]
            guide.position_tol = self.config.get("anchor_position_tolerance_m", 0.02)
            guide.angle_tol = np.deg2rad(
                self.config.get("anchor_orientation_tolerance_deg", 10)
            )
            guide.hold_grip = self.config.get("anchor_hold_grip", False)
            guide.guidance_gain = self.config.get("anchor_guidance_gain", 0.5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = self.policy.infer(obs)["actions"]
        # The active single-anchor window must not change the actuator on a hold.
        hold = len(targets) == 1 and next(iter(targets.values()))[6] == 0
        poses = []
        current = state
        for row in rows:
            delta = np.clip(row[:6], -1, 1) * self.scale
            rotation = Rotation.from_rotvec(delta[3:]) * Rotation.from_rotvec(
                current[3:6]
            )
            current = np.r_[
                current[:3] + delta[:3],
                rotation.as_rotvec(),
                0.0 if hold else np.clip(row[6], -1, 1),
            ]
            poses.append(current)
        if len(poses) != horizon or not np.isfinite(poses).all():
            raise ValueError("Invalid policy window")
        for index, goal in targets.items():
            if not anchor_matches(poses[index], goal, self.config, measured=False):
                raise ValueError("Policy missed constrained endpoint")
        return poses

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
