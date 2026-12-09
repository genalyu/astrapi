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
        self.dual = args["qpos_dim"] == 16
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
        self.request(dict(cmd="reset", mode=os.environ.get("ASTRAPI_N0_MODE", "n0")))

    def close(self):
        self.socket.close(linger=0)

    def eval(self, task, observation):
        arms = [task._robot_manager]
        if self.dual:
            arms.append(task._robot_manager_b)
        if not self.chunk:
            state = []
            for arm in arms:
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
            if rows.shape != expected or not np.isfinite(rows).all():
                raise ValueError(f"Invalid joint chunk {rows.shape}")
            self.chunk.extend(rows)
        row = self.chunk.popleft()
        for arm, joints in zip(arms,row.reshape(-1,8)):
            arm.set_arm(torch.as_tensor(joints[:7],device=arm.robot.device),force=True)
            arm.set_gripper(float(joints[7]),force=True)
        for _ in range(2):
            task._step()
        task.take_action_cnt += 1
        if task.check_success():
            task.eval_success = True
