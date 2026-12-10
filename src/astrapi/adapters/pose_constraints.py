"""World-frame TCP constraints for LIBERO."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def error(target, actual):
    return np.r_[target[:3]-actual[:3],
                 (Rotation.from_rotvec(target[3:6])*Rotation.from_rotvec(actual[3:6]).inv()).as_rotvec()]


class JointIK:
    def __init__(self, sim, controller, site_offset):
        import mujoco
        self.offset = site_offset
        self.mj = mujoco
        self.model = sim.model._model
        self.data = mujoco.MjData(self.model)
        self.site = sim.model.site_name2id(controller.eef_name)
        self.indices = np.asarray(controller.qpos_index)
        ids = [np.flatnonzero(self.model.jnt_qposadr == i).item() for i in self.indices]
        self.bounds = self.model.jnt_range[ids].T

    def forward(self, qpos, joints):
        self.data.qpos[:] = qpos
        self.data.qpos[self.indices] = joints
        self.mj.mj_kinematics(self.model, self.data)
        rotation = Rotation.from_matrix(self.data.site_xmat[self.site].reshape(3, 3))
        return np.r_[self.data.site_xpos[self.site], (rotation * self.offset.inv()).as_rotvec()]

    def solve(self, qpos, target):
        def residual(q):
            return error(target, self.forward(qpos, q))
        seed = qpos[self.indices]
        def objective(q):
            return np.r_[residual(q),0.0001*(q-seed)]
        fit = least_squares(objective,np.clip(qpos[self.indices],*self.bounds),bounds=self.bounds,
                            max_nfev=100,gtol=1e-11,ftol=1e-11,xtol=1e-11)
        diff = residual(fit.x)
        if np.linalg.norm(diff[:3]) > 0.001 or np.linalg.norm(diff[3:]) > 0.01:
            raise ValueError(f"Unreachable TCP anchor; IK residual {fit.fun.tolist()}")
        return np.r_[fit.x,(target[6]+1)/2]


class OSCProjection:
    """Project a clean OSC sequence onto cumulative SE(3) endpoint constraints."""
    def __init__(self,state,scale,targets,committed,stats):
        self.state, self.scale = state,scale
        self.targets, self.prefix = sorted(targets.items()),committed
        self.lo = np.asarray(stats.q01)
        self.span = np.asarray(stats.q99)-self.lo+1e-6

    def __call__(self,latent):
        import torch
        z = latent[0,:,:7].detach().float().cpu().numpy()
        rows = np.clip((z+1)*self.span/2+self.lo,-1,1)
        rows[:len(self.prefix)] = self.prefix
        pos = self.state[:3].copy()
        rot = Rotation.from_rotvec(self.state[3:6])
        for row in self.prefix:
            pos += row[:3]*self.scale[:3]
            rot = Rotation.from_rotvec(row[3:6]*self.scale[3:])*rot
        start = len(self.prefix)
        for i,goal in self.targets:
            segment = rows[start:i+1]
            n = len(segment)
            end = Rotation.from_rotvec(goal[3:6])
            xyz = segment[:,:3]*self.scale[:3]
            xyz += (goal[:3]-pos-xyz.sum(axis=0))/n
            orientations = []
            last = rot
            for row in segment:
                last = Rotation.from_rotvec(row[3:6]*self.scale[3:])*last
                orientations.append(last)
            correction = (end*last.inv()).as_rotvec()
            last = rot
            for j,nominal in enumerate(orientations):
                desired = Rotation.from_rotvec(correction*((j+1)/n))*nominal
                segment[j,3:6] = (desired*last.inv()).as_rotvec()/self.scale[3:]
                last = desired
            segment[:,:3] = xyz/self.scale[:3]
            if np.max(np.abs(segment[:,:6])) > 1+1e-6:
                segment[:,:3] = (goal[:3]-pos)/(n*self.scale[:3])
                segment[:,3:6] = (end*rot.inv()).as_rotvec()/(n*self.scale[3:])
                if np.max(np.abs(segment[:,:6])) > 1+1e-5:
                    raise ValueError("OSC target exceeds per-tick command bounds")
            segment[-1,6] = goal[6]
            start,pos,rot = i+1,goal[:3],end
        projected = latent.clone()
        projected[0,:,:7] = torch.as_tensor(2*(rows-self.lo)/self.span-1,device=latent.device,dtype=latent.dtype)
        return projected
