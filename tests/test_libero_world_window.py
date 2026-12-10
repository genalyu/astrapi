import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np

from astrapi.adapters.libero import LiberoAdapter


class WorldWindowTest(unittest.TestCase):
    def test_osc_absolute_output_and_rolling_prefix(self):
        adapter = LiberoAdapter.__new__(LiberoAdapter)
        adapter.config = {"horizon": 3}
        adapter.base_joint = False
        adapter.scale = np.ones(6)
        adapter.action_stats = Mock(q01=-np.ones(7), q99=np.ones(7))
        adapter.policy = Mock()
        native = np.zeros((3, 7))
        native[:, 0] = 0.02
        adapter.policy.infer.return_value = {"actions": native}
        goal = np.array([1.04, 0, 0, 0, 0, 0, 0])
        state = np.array([1., 0, 0, 0, 0, 0, 0, 0])
        with patch("torch.autocast", return_value=nullcontext()):
            first = adapter.window(state, {"observed_step": 0}, {1: goal}, [])
            np.testing.assert_array_equal(first[1], goal)
            np.testing.assert_allclose(first[:, 0], [1.02, 1.04, 1.06])
            state[0] = 0.998  # Simulated tracking error at the next observation.
            second = adapter.window(state, {"observed_step": 1}, {}, first[1:2])
            np.testing.assert_array_equal(second[0], goal)
            np.testing.assert_allclose(second[:, 0], [1.04, 1.06, 1.08])
