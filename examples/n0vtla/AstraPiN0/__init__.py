"""UniVTAC and NeoSim evaluation plugin for the N0 simulation server."""
from collections import deque
import io
import os

import msgpack
import numpy as np
from PIL import Image
import torch
import zmq


def png(tensor):
    array = np.squeeze(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)[..., :3]
    if array.dtype != np.uint8:
        array = np.clip(array * (255 if array.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


class Policy:
    def __init__(self, args):
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, 450000)
        self.socket.connect(os.environ.get("ASTRAPI_N0_ADDR","tcp://127.0.0.1:19556"))
        self.eef = args.get("action_space") == "eef"
        self.dual = args.get("arms") == 2 if self.eef else args["qpos_dim"] == 16
        self.prompt = args["prompt"]
        self.chunk = deque()

    def request(self, msg):
        self.socket.send(msgpack.packb(msg, use_bin_type=True))
        reply = msgpack.unpackb(self.socket.recv(),raw=False)
        if reply["status"] != "ok":
            raise RuntimeError(reply.get("message"))
        return reply

    def reset(self):
        self.chunk.clear()
        self.ik_misses = 0
        msg = dict(cmd="reset",mode=os.environ.get("ASTRAPI_N0_MODE","n0"))
        if self.eef:
            msg["policy_seed"] = int(os.environ.get("ASTRAPI_POLICY_SEED","101"))
        self.request(msg)

    def close(self):
        self.socket.close(linger=0)

    def eval(self, task, observation):
        arms = [task._robot_manager]
        if self.dual:
            arms.append(task._robot_manager_b)
        if not self.chunk:
            state = []
            for arm in arms:
                if self.eef:
                    from scipy.spatial.transform import Rotation
                    pose = arm.get_ee_pose()
                    q = np.asarray(pose.q).reshape(4)
                    rot = Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
                    state.extend(np.r_[np.asarray(pose.p).reshape(3),rot[:,:2].T.ravel()].tolist())
                else:
                    state.extend(np.asarray(arm.get_qpos()).reshape(-1)[:7].tolist())
                state.append(float(arm.get_gripper_qpos()))
            msg = dict(cmd="predict",state=state,prompt=self.prompt)
            cams = {"head":"image","wrist":"wrist_image"}
            tactile = {"left_tactile":"left_tactile","right_tactile":"right_tactile"}
            if self.dual:
                cams["wrist_b"] = "secondary_image"
                tactile.update(left_tactile_b="left_b_tactile",right_tactile_b="right_b_tactile")
            for section, mapping in (("observation",cams),("tactile",tactile)):
                for key, wire in mapping.items():
                    msg["observation/"+wire] = png(observation[section][key]["rgb"])
            rows = np.asarray(self.request(msg)["actions"],dtype=np.float32)
            expected = (16,16) if self.dual else (50,8)
            if self.eef:
                expected = (50,10*len(arms))
            if rows.shape != expected or not np.isfinite(rows).all():
                raise ValueError(f"Invalid joint chunk {rows.shape}")
            self.chunk.extend(rows)
        row = self.chunk.popleft()
        if self.eef:
            from envs._base_task import Pose
            from scipy.spatial.transform import Rotation
            for arm, command in zip(arms,row.reshape(-1,10)):
                c1,c2 = command[3:6],command[6:9]
                c1 = c1 / max(np.linalg.norm(c1),1e-8)
                c2 = c2 - c1 * np.dot(c1,c2)
                c2 = c2 / max(np.linalg.norm(c2),1e-8)
                matrix = np.column_stack((c1,c2,np.cross(c1,c2)))
                quat = Rotation.from_matrix(matrix).as_quat()[[3,0,1,2]]
                ik = arm.solve_ik(Pose(p=command[:3].tolist(),q=quat.tolist()))
                if ik["status"] == "Success":
                    arm.set_arm(ik["position"],force=True)
                else:
                    self.ik_misses += 1
                arm.set_gripper(float(command[9]),force=True)
        else:
            for arm, joints in zip(arms,row.reshape(-1,8)):
                arm.set_arm(torch.as_tensor(joints[:7],device=arm.robot.device),force=True)
                arm.set_gripper(float(joints[7]),force=True)
        for _ in range(2):
            task._step()
        task.take_action_cnt += 1
        if task.check_success():
            task.eval_success = True
        if self.eef and (task.eval_success or task.take_action_cnt % 50 == 0):
            print(f"base_eef step={task.take_action_cnt} total_failed_arm_ik={self.ik_misses}",flush=True)
