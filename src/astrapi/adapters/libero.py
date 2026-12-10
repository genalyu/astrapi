"""LIBERO OSC_POSE adapter for the 10-action pi0.5 LIBERO checkpoint."""
import json
import os
from pathlib import Path
import base64
import io
import sys
from astrapi.adapters.pose_constraints import JointIK, OSCProjection, error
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
    joint_anchors = False
    joint_control = False
    window_action_dim = 7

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
        self.joint_anchors = config.get("astra_anchor_space", "tcp") == "franka_joint"
        if self.joint_anchors and config.get("action_space") != "franka_joint":
            raise ValueError("Joint anchors require the Franka joint policy")
        self.joint_control = config.get("execution_controller") == "joint_position"
        if self.joint_control:
            if not self.joint_anchors:
                raise ValueError("Joint execution requires Franka joint anchors")
            self.window_action_dim = 8
        self.config = config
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
        self.action_stats = stats["actions"]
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
        self.env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                                      controller="JOINT_POSITION" if self.joint_control else "OSC_POSE")
        self.env.seed(seed)
        self.env.reset()
        # Upstream LIBERO init files contain NumPy arrays serialized with torch.
        states = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        initial = torch.load(states, map_location="cpu", weights_only=False)[episode]
        obs = self.env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = self.env.step([0.] * (7 if self.joint_control else 6) + [-1.])
        torch.manual_seed(seed + episode)
        ctrl = self.env.env.robots[0].controller
        ctrl.update(force=True)
        if self.joint_control:
            # Robosuite's standard action path normally interprets each row as a delta.
            # Its explicit set_qpos argument uses the same PD loop with absolute targets.
            delta_set_goal = ctrl.set_goal
            ctrl.set_goal = lambda q: delta_set_goal(q, set_qpos=np.asarray(q))
        self.site_offset = Rotation.from_quat(obs["robot0_eef_quat"]).inv()*Rotation.from_matrix(ctrl.ee_ori_mat)
        self.previous_window = None
        self.tick = 0
        self.targets = {}
        self.segment = None
        self.anchor_checks = []
        if self.base_joint:
            self.ik = JointIK(self.env.env.sim,ctrl,self.site_offset)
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
            sensors["qpos"] = self.env.env.sim.data.qpos.copy()
            sensors["joint_state"] = np.r_[ctrl.joint_pos.copy(),closure]
            sensors["jacobian"] = ctrl.J_full.copy()
        sensors["observed_step"] = self.tick
        sensors["prompt"] = self.prompt
        return state, sensors

    def step(self, action):
        if self.joint_control:
            command = np.r_[action[:7], np.clip(2*action[7]-1, -1, 1)]
            obs, _, done, _ = self.env.step(command.tolist())
            ctrl = self.env.env.robots[0].controller
            np.testing.assert_allclose(ctrl.goal_qpos, action[:7], atol=1e-6, rtol=0)
            self.tick += 1
            state, sensors = self.pack(obs)
            if self.tick in self.targets:
                goal = self.targets.pop(self.tick)
                np.testing.assert_allclose(action[:7], goal[:7], atol=1e-6, rtol=0)
                joint_error = sensors["joint_state"][:7] - goal[:7]
                tcp = self.ik.forward(sensors["qpos"], goal[:7])
                diff = error(tcp, state)
                dist, angle = np.linalg.norm(diff[:3]), np.linalg.norm(diff[3:])
                self.anchor_checks.append(dict(step=self.tick, joint_error_rad=joint_error.tolist(),
                    position_error_m=float(dist), orientation_error_rad=float(angle),
                    passed=bool(dist <= self.config.get("position_tolerance_m", 0.005) and
                                angle <= self.config.get("orientation_tolerance_rad", np.deg2rad(3)))))
            return state, sensors, bool(done)
        if self.config.get("mode") != "astra_direct":
            ctrl = self.env.env.robots[0].controller
            ctrl.update(force=True)
            actual_rot = Rotation.from_matrix(ctrl.ee_ori_mat) * self.site_offset.inv()
            actual = np.r_[ctrl.ee_pos, actual_rot.as_rotvec()]
            action = np.r_[np.clip(error(action, actual) / self.scale, -1, 1), action[6]]
        due = min(self.targets,default=None)
        if due is not None:
            goal = self.targets[due]
            ctrl = self.env.env.robots[0].controller
            ctrl.update(force=True)
            actual = np.r_[ctrl.ee_pos,(Rotation.from_matrix(ctrl.ee_ori_mat)*self.site_offset.inv()).as_rotvec()]
            if self.segment is None or self.segment[0] != due or not np.array_equal(self.segment[1],goal):
                self.segment = due,goal.copy(),self.tick,actual.copy()
            _,_,origin_tick,origin = self.segment
            left = due-self.tick
            # Track a bounded corridor between anchors. Shrink the permitted position
            # and orientation deviations to zero ahead of the measured deadline.
            travel = max(1,due-origin_tick-4)
            f = min(1.,(self.tick+1-origin_tick)/travel)
            ref_rot = Rotation.from_rotvec(f*error(goal,origin)[3:])*Rotation.from_rotvec(origin[3:6])
            ref = np.r_[(1-f)*origin[:3]+f*goal[:3],ref_rot.as_rotvec()]
            delta = error(ref,actual)
            servo = (2.8*delta-0.035*np.r_[ctrl.ee_pos_vel,ctrl.ee_ori_vel])/self.scale
            radius = np.minimum(np.ones(6),np.r_[np.full(3,0.012),np.full(3,0.08)]/self.scale)
            freedom = radius * min(1.,max(0.,(left-5)/5.))
            command = np.clip(action[:6],servo-freedom,servo+freedom)
            action = np.r_[np.clip(command,-1,1),goal[6] if left==1 else action[6]]
        obs, _, done, _ = self.env.step(action.tolist())
        self.tick += 1
        if due == self.tick:
            actual = np.r_[obs["robot0_eef_pos"],Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec()]
            diff = error(self.targets.pop(due),actual)
            dist,angle = np.linalg.norm(diff[:3]),np.linalg.norm(diff[3:])
            passed = bool(dist <= self.config.get("position_tolerance_m",0.005) and
                          angle <= self.config.get("orientation_tolerance_rad",np.deg2rad(3)))
            self.anchor_checks.append(dict(step=due,position_error_m=float(dist),
                                          orientation_error_rad=float(angle),passed=passed))
        return *self.pack(obs), bool(done)

    def set_execution_targets(self, points):
        # The old schedule has already governed the concurrently dispatched RTC prefix.
        if self.joint_anchors and not self.joint_control:
            qpos = self.env.env.sim.data.qpos.copy()
            points = {s: np.r_[self.ik.forward(qpos, row[:7]), 2*row[7]-1] for s,row in points.items()}
        self.targets = {s:np.asarray(p,dtype=float) for s,p in points.items() if s>self.tick}

    def window(self,state,sensors,targets,committed):
        h = self.config["horizon"]
        dim = 8 if self.base_joint else 7
        if self.joint_control:
            obs = {**sensors, "observation/state": sensors["joint_state"]}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rows = sample_window(self.policy, obs, h, dim, targets, committed, condition_first=bool(targets))
            rows = np.asarray(rows, dtype=float)
            if len(committed):
                rows[:len(committed)] = committed
            for i, target in targets.items():
                rows[i] = target
            return rows
        pose_prefix = np.asarray(committed, dtype=float).reshape(-1, 7)
        tick = sensors["observed_step"]
        committed = np.empty((0, dim))
        if len(pose_prefix):
            old_tick, old_native, old_poses = self.previous_window
            offset = tick - old_tick
            end = offset + len(pose_prefix)
            np.testing.assert_array_equal(old_poses[offset:end], pose_prefix)
            committed = old_native[offset:end]
        projection_state = state.copy()
        if len(committed) and not self.base_joint:
            # Integrating the cached native prefix must end at its committed world pose.
            projection_state[:3] = pose_prefix[-1,:3] - (committed[:,:3]*self.scale[:3]).sum(axis=0)
            rotation = Rotation.from_rotvec(pose_prefix[-1,3:6])
            for row in reversed(committed):
                rotation = Rotation.from_rotvec(-row[3:6]*self.scale[3:]) * rotation
            projection_state[3:6] = rotation.as_rotvec()
        obs = {**sensors,"observation/state":sensors["joint_state"] if self.base_joint else state}
        with torch.autocast("cuda",dtype=torch.bfloat16):
            if targets and not self.base_joint:
                prefix = np.asarray(committed,dtype=float).reshape(-1,dim)
                obs["pose_projector"] = OSCProjection(projection_state,self.scale,targets,prefix,self.action_stats)
                rows = self.policy.infer(obs)["actions"]
            else:
                anchors = targets if self.joint_anchors else {i:self.ik.solve(sensors["qpos"],pose) for i,pose in targets.items()}
                rows = sample_window(self.policy,obs,h,dim,anchors,committed,condition_first=bool(targets))
        rows = np.asarray(rows,dtype=float)
        if rows.shape != (h,dim) or not np.isfinite(rows).all():
            raise ValueError("Invalid constrained policy output")
        if len(committed):
            np.testing.assert_allclose(rows[:len(committed)],committed,atol=1e-5,rtol=0)
            rows[:len(committed)] = committed
        poses = np.empty((h, 7))
        poses[:len(pose_prefix)] = pose_prefix
        current = pose_prefix[-1] if len(pose_prefix) else state
        for i in range(len(pose_prefix), h):
            row = rows[i]
            if self.base_joint:
                tcp = self.ik.forward(sensors["qpos"], row[:7])
                pose = np.r_[tcp, np.clip(2*row[7]-1, -1, 1)]
            else:
                delta = np.clip(row[:6], -1, 1)*self.scale
                rotation = Rotation.from_rotvec(delta[3:]) * Rotation.from_rotvec(current[3:6])
                pose = np.r_[current[:3]+delta[:3], rotation.as_rotvec(), np.clip(row[6], -1, 1)]
            # Sampling already enforced the anchor in native coordinates. Preserve
            # its original world-frame representation across IK/FK and rotvec roundoff.
            if i in targets and self.joint_anchors:
                np.testing.assert_allclose(row, targets[i], atol=1e-6, rtol=0)
            elif i in targets:
                diff = error(targets[i], pose)
                if np.linalg.norm(diff[:3]) > 0.00101 or np.linalg.norm(diff[3:]) > 0.0101:
                    raise ValueError("Native action sequence misses its world-frame anchor")
                pose = targets[i]
            poses[i] = pose
            current = poses[i]
        self.previous_window = tick, rows, poses.copy()
        return poses

    def plan(self, state, sensors, meta, turn):
        images = []
        for key in ("observation/image","observation/wrist_image"):
            buffer = io.BytesIO()
            Image.fromarray(sensors[key]).save(buffer, format="JPEG")
            images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        joint = self.joint_anchors
        size = 8 if joint else 7
        field = "joints" if joint else "pose"
        vector = {"type":"array","items":{"type":"number"},"minItems":size,"maxItems":size}
        waypoint = {"type":"object","properties":{"step":{"type":"integer"},field:vector},
                    "required":["step",field],"additionalProperties":False}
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
        if joint:
            prompt = (f"Plan the Franka Panda task: {sensors['prompt']}. Third-person and wrist views attached. "
                      f"At global step {step} current absolute q1..q7 (rad) and closure are "
                      f"{sensors['joint_state'].tolist()}. Joint limits (lower, upper) are "
                      f"{self.ik.bounds.T.tolist()}. Current world TCP XYZ, rotvec and fingers: {state.tolist()}. "
                      "Return several reachable absolute joint targets from here to completion, "
                      "in increasing future GLOBAL steps. Each joints vector is [q1,q2,q3,q4,q5,q6,q7,closure], "
                      "radians, closure 0 open and 1 closed. First anchor within 8 steps. Return only schema JSON.")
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
            i, row = item["step"], np.asarray(item[field],dtype=float)
            if (type(i) is not int or i <= previous or row.shape != (size,) or
                    not np.isfinite(row).all() or (not joint and abs(row[6]) > 1)):
                raise ValueError("Invalid Astra waypoint")
            if joint and (np.any(row[:7] < self.ik.bounds[0]) or np.any(row[:7] > self.ik.bounds[1]) or not 0 <= row[7] <= 1):
                raise ValueError("Astra joint target outside Franka limits")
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
