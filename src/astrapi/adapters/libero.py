"""LIBERO OSC_POSE adapter for the 10-action pi0.5 LIBERO checkpoint."""
import json
import os
from pathlib import Path
import base64
import io
import sys
from astrapi.astra import request
from astrapi.astra_worker import generate
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from safetensors.torch import load_model

from astrapi import transforms as T
from astrapi.models.pi0_config import Pi0Config
from astrapi.models.tokenizer import PaligemmaTokenizer
from astrapi.models_pytorch.pi0_pytorch import PI0Pytorch
from astrapi.policies.libero_policy import LiberoInputs, LiberoOutputs
from astrapi.policies.policy import Policy
from astrapi.rolling import sample_window
from astrapi.shared.normalize import load


def joint_outputs(data):
    return {"actions":np.asarray(data["actions"])[:,:8]}


class LiberoAdapter:
    def __init__(self, config):
        if config.get("libero_root"):
            source = Path(os.path.expandvars(config["libero_root"])).expanduser().resolve()
            package = source/"libero/libero"
            if not (package/"bddl_files").is_dir():
                raise ValueError(f"Expected LIBERO source checkout at {source}")
            sys.path.insert(0, str(source))
            if "LIBERO_CONFIG_PATH" not in os.environ:
                location = Path.home()/".cache"/"astrapi"/"libero"
                location.mkdir(parents=True, exist_ok=True)
                # A checkout-specific config avoids changing the user's LIBERO defaults.
                import hashlib
                location = location/hashlib.sha256(str(source).encode()).hexdigest()[:16]
                location.mkdir(exist_ok=True)
                (location/"config.yaml").write_text(json.dumps(dict(benchmark_root=str(package),
                    bddl_files=str(package/"bddl_files"), init_states=str(package/"init_files"),
                    assets=str(package/"assets"), datasets=str(source/"datasets"))))
                os.environ["LIBERO_CONFIG_PATH"] = str(location)
        from libero.libero import benchmark
        self.config = config
        self.anchor_gain = float(config.get("anchor_gain", 1.0))
        if not 0 <= self.anchor_gain <= 1:
            raise ValueError("anchor_gain must be in [0,1]")
        self.suite = benchmark.get_benchmark_dict()[config["suite"]]()
        self.env = None
        if config.get("mode") == "astra_direct":
            self.base_joint = False
            return
        root = Path(os.path.expandvars(config["checkpoint"])).expanduser()
        self.device = config.get("device", "cuda:0")
        base = config.get("action_space") == "franka_joint"
        cfg = Pi0Config(pi05=True, action_horizon=config["horizon"], discrete_state_input=base,
                        pytorch_compile_mode=None)
        model = PI0Pytorch(cfg)
        load_model(model, str(root/"model.safetensors"), strict=True)
        model.eval().requires_grad_(False)
        stats = load(root/"assets/franka" if base else root)
        self.base_joint = base
        delta_mask = T.make_bool_mask(7,-1)
        self.latent_dim = cfg.action_dim
        self.policy = Policy(model, is_pytorch=True, pytorch_device=self.device, transforms=[
            LiberoInputs(cfg.model_type), *([T.DeltaActions(delta_mask)] if base else []), T.Normalize(stats, use_quantiles=True),
            T.ResizeImages(224,224), T.TokenizePrompt(PaligemmaTokenizer(cfg.max_token_len,
                path=Path(os.path.expandvars(config["tokenizer"])) if base else root/"tokenizer.model"), discrete_state_input=base), T.PadStatesAndActions(32)],
            output_transforms=[T.Unnormalize(stats, use_quantiles=True), *([T.AbsoluteActions(delta_mask), joint_outputs] if base else [LiberoOutputs()])])

    def reset(self, task_id, episode, seed):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        self.close()
        task = self.suite.get_task(task_id)
        self.prompt = task.language
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        self.env.seed(seed)
        self.env.reset()
        # Upstream LIBERO init files contain NumPy arrays serialized with torch.
        states = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        initial = torch.load(states, map_location="cpu", weights_only=False)[episode]
        obs = self.env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = self.env.step([0.,0.,0.,0.,0.,0.,-1.])
        torch.manual_seed(seed + episode)
        ctrl = self.env.env.robots[0].controller
        self.scale = np.asarray(ctrl.output_max) / np.asarray(ctrl.input_max)
        return self.pack(obs)

    def pack(self, obs):
        state = np.r_[obs["robot0_eef_pos"], Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                      obs["robot0_gripper_qpos"]]
        sensors = {name: np.ascontiguousarray(obs[key][::-1, ::-1])
                   for name,key in [("observation/image","agentview_image"),
                                    ("observation/wrist_image","robot0_eye_in_hand_image")]}
        if self.base_joint:
            ctrl = self.env.env.robots[0].controller
            ctrl.update(force=True)
            closure = np.clip(1.0 - abs(np.diff(state[-2:])[0])/0.08,0,1)
            sensors["joint_state"] = np.r_[ctrl.joint_pos.copy(),closure]
            sensors["jacobian"] = ctrl.J_full.copy()
        sensors["prompt"] = self.prompt
        return state, sensors

    def step(self, action):
        if self.base_joint:
            ctrl = self.env.env.robots[0].controller
            ctrl.update(force=True)
            twist = ctrl.J_full @ (action[:7] - ctrl.joint_pos)
            action = np.r_[np.clip(twist/self.scale,-1,1),np.clip(2*action[7]-1,-1,1)]
        obs, _, done, _ = self.env.step(action.tolist())
        return *self.pack(obs), bool(done)

    def window(self, state, sensors, targets, committed):
        if self.base_joint:
            return self.joint_window(state,sensors,targets,committed)
        observation = {**sensors, "observation/state":state}
        noise = None
        if targets:
            # Reuse the nominal sample's latent when imposing the OSC correction.
            noise = torch.randn((self.config["horizon"], self.latent_dim), device=self.device).cpu().numpy()
        def sample(anchors):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return sample_window(self.policy, observation, self.config["horizon"], 7, anchors, committed, noise=noise)
        def exact_prefix(actions):
            result = actions.astype(float, copy=False)
            if len(committed):
                np.testing.assert_allclose(result[:len(committed)], committed, atol=1e-5, rtol=0)
                result[:len(committed)] = committed
            return result

        raw = exact_prefix(sample({}))
        if not targets:
            return raw
        # Convert absolute world poses to local OSC commands using the nominal pi rollout.
        # Tracking dynamics make endpoint position approximate; reobserve every stride.
        pos, rot = state[:3].copy(), Rotation.from_rotvec(state[3:6])
        anchors = {}
        for i, row in enumerate(raw):
            if i in targets:
                goal = targets[i]
                delta = np.r_[goal[:3]-pos, (Rotation.from_rotvec(goal[3:6])*rot.inv()).as_rotvec()]
                correction = np.r_[np.clip(delta/self.scale,-1,1), goal[6]]
                row = row + self.anchor_gain * (correction - row)
                anchors[i] = row
            step = np.clip(row[:6],-1,1)*self.scale
            pos += step[:3]
            rot = Rotation.from_rotvec(step[3:])*rot
        return exact_prefix(sample(anchors))

    def joint_window(self, state, sensors, targets, committed):
        q = sensors["joint_state"]
        jac = sensors["jacobian"]
        obs = {**sensors,"observation/state":q}
        h = self.config["horizon"]
        noise = torch.randn((h,self.latent_dim),device=self.device).cpu().numpy() if targets else None
        def sample(anchors):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                rows = sample_window(self.policy,obs,h,8,anchors,committed,noise=noise).astype(float)
            if len(committed):
                rows[:len(committed)] = committed
            return rows
        nominal = sample({})
        if not targets:
            return nominal
        anchors = {}
        inverse = jac.T @ np.linalg.inv(jac @ jac.T + 0.001*np.eye(6))
        for i, pose in targets.items():
            twist = np.r_[pose[:3]-state[:3],
                          (Rotation.from_rotvec(pose[3:6])*Rotation.from_rotvec(state[3:6]).inv()).as_rotvec()]
            goal = np.r_[q[:7]+inverse@twist, (pose[6]+1)/2]
            anchors[i] = nominal[i] + self.anchor_gain*(goal-nominal[i])
        return sample(anchors)

    def plan(self, state, sensors, meta, turn):
        images = []
        for key in ("observation/image","observation/wrist_image"):
            buffer = io.BytesIO()
            Image.fromarray(sensors[key]).save(buffer, format="JPEG")
            images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        vector = {"type":"array","items":{"type":"number"},"minItems":7,"maxItems":7}
        waypoint = {"type":"object","properties":{"step":{"type":"integer"},"pose":vector},
                    "required":["step","pose"],"additionalProperties":False}
        stages = self.config.get("stage_instructions", False)
        if stages:
            waypoint["properties"]["instruction"] = {"type":"string"}
            waypoint["required"].append("instruction")
        schema = {"type":"object","properties":{"waypoints":{"type":"array","items":waypoint}},
                  "required":["waypoints"],"additionalProperties":False}
        step = meta["observed_step"]
        prompt = (f"Plan robot task: {sensors['prompt']}. Third-person and wrist views attached. "
                  f"At global step {step} the current world XYZ in meters, world rotation vector "
                  f"in radians and two finger positions are {state.tolist()}. Choose several reachable "
                  "absolute TCP waypoints from here to completion. Pose is [x,y,z,rx,ry,rz,gripper]; "
                  "gripper -1 open, +1 close. Use increasing future GLOBAL step indices. "
                  "First anchor within 8 steps; cover the remaining task. Return only the schema JSON.")
        if stages:
            prompt += (" For every waypoint include a short natural-language manipulation instruction for "
                       "the phase leading up to it. Preserve object identities and spatial qualifiers. "
                       "Use the actual visible state for recovery. An episode has a 20 Hz action clock; "
                       "a pick and transfer typically occupies many tens of actions.")
        if stages and self.config.get("skill_phrasing", False):
            prompt += (" Phrase instructions like LIBERO task descriptions, e.g. 'open the top drawer of "
                       "the cabinet'. Repeat the same instruction throughout a whole object-level skill, "
                       "including its approach, grasp, movement and release waypoints. Change instruction "
                       "only when moving to the next independently meaningful manipulation goal.")
        packet = dict(prompt=prompt, schema=schema, images=images)
        endpoint = self.config.get("astra_socket") or os.environ.get("ASTRAPI_ASTRA_SOCKET")
        timeout = self.config.get("astra_timeout", 180)
        if self.config.get("planner_model") == "qwen4-max":
            from astrapi.qwen import generate as qwen_generate
            plan = qwen_generate(packet, timeout=timeout)
            print(f"qwen4-max episode={meta['episode']} turn={turn} observed_step={step} waypoints={len(plan['waypoints'])}", flush=True)
        elif endpoint:
            plan = request(endpoint, packet, timeout=timeout+10)
        else:
            plan = generate(packet, executable=self.config.get("astra_command","codex"),
                            model=self.config.get("astra_model","gpt-6.2-astra"), timeout=timeout)
        points = {}
        previous = step
        for item in plan["waypoints"]:
            i, row = item["step"], np.asarray(item["pose"],dtype=float)
            if (type(i) is not int or i <= previous or row.shape != (7,) or
                    not np.isfinite(row).all() or abs(row[6]) > 1):
                raise ValueError("Invalid Astra waypoint")
            points[i] = row
            previous = i
        if not points:
            raise ValueError("Empty Astra plan; simulator determines completion")
        guide = {"status":"move","source_step":step}
        if stages:
            guide["instructions"] = [(w["step"], w["instruction"]) for w in plan["waypoints"]]
        return guide, points

    def condition_observation(self, sensors, guide, boundary):
        for step, prompt in guide.get("instructions", ()):
            if step > boundary:
                return {**sensors, "prompt":prompt}
        return sensors

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
