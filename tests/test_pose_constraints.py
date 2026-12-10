import types
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from astrapi.adapters.pose_constraints import OSCProjection
from astrapi.models_pytorch.astra_guidance import projected_flow


class PoseConstraintsTest(unittest.TestCase):
    def test_prefix_and_two_world_pose_endpoints(self):
        scale = np.array([0.05]*3+[0.5]*3)
        start = np.array([0.1,0.2,0.3,0.4,0.1,0.2])
        prefix = np.array([[0.1,-0.1,0.1,0.1,0.1,0,1]])
        targets = {4:np.array([0.13,0.23,0.28,0.55,0.14,0.19,-1]),
                   7:np.array([0.16,0.21,0.31,0.5,0.15,0.17,1])}
        stats = types.SimpleNamespace(q01=-np.ones(7),q99=np.ones(7)-1e-6)
        project = OSCProjection(start,scale,targets,prefix,stats)
        noise = torch.randn((1,8,32),generator=torch.Generator().manual_seed(7))
        rows = projected_flow(noise,lambda x,t: torch.zeros_like(x),4,project)[0,:,:7].numpy()
        np.testing.assert_allclose(rows[0],prefix[0],atol=1e-6)
        pos,rot = start[:3].copy(),Rotation.from_rotvec(start[3:])
        for i,row in enumerate(rows):
            pos += row[:3]*scale[:3]
            rot = Rotation.from_rotvec(row[3:6]*scale[3:])*rot
            if i in targets:
                np.testing.assert_allclose(pos,targets[i][:3],atol=1e-6)
                self.assertLess((rot*Rotation.from_rotvec(targets[i][3:6]).inv()).magnitude(),1e-6)
                self.assertAlmostEqual(row[6],targets[i][6])

    def test_first_velocity_call_sees_anchor_and_changes_free_rows(self):
        noise = torch.zeros((1, 50, 1))
        mask = torch.zeros_like(noise, dtype=torch.bool)
        mask[:, 34] = True

        def sample(goal):
            target = torch.full_like(noise, goal)
            first_input = []

            def velocity(x, time):
                first_input.append(x[:, 34].item())
                return x[:, 34:35].expand_as(x)

            actions = projected_flow(noise, velocity, 4, lambda x: torch.where(mask, target, x))
            return first_input[0], actions

        first_positive, positive = sample(1.0)
        first_negative, negative = sample(-1.0)
        self.assertGreater(first_positive, first_negative)
        self.assertEqual(positive[0, 34].item(), 1.0)
        self.assertEqual(negative[0, 34].item(), -1.0)
        self.assertTrue(torch.all(positive[:, :34] != negative[:, :34]))
