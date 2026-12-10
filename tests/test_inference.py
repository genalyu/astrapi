import unittest
import numpy as np

from astrapi.inference import run_episode
from astrapi.rtc import RTCQueue


class Environment:
    def reset(self, task, episode, seed):
        self.trace = []
        return np.zeros(2), {}

    def step(self, action):
        self.trace.append(action.tolist())
        return action.copy(), {}, len(self.trace) == 11

    def plan(self, state, sensors, meta, turn):
        return {"status":"move"}, {6:[1,0], 11:[1,1]}

    def window(self, state, sensors, anchors, committed):
        chunk = np.tile(state, (8,1))
        for i, row in anchors.items():
            chunk[i] = row
        if len(committed):
            chunk[:len(committed)] = committed
        return chunk


class InferenceTests(unittest.TestCase):
    def test_shared_driver(self):
        for mode in ("pi", "rtc", "astra_rtc"):
            with self.subTest(mode=mode):
                env = Environment()
                result = run_episode(env, dict(mode=mode, horizon=8, action_dim=2, stride=4,
                    delay=1, seed=0, max_steps=20), 0, 0)
                self.assertTrue(result["success"])
                self.assertEqual(len(env.trace), 11)
                if mode == "astra_rtc":
                    self.assertEqual(env.trace[5], [1,0])
                    self.assertEqual(env.trace[10], [1,1])

    def test_missed_anchor_is_reported_through_task_completion(self):
        class TrackingEnvironment(Environment):
            def step(self, action):
                state = super().step(action)
                if len(self.trace) == 6:
                    self.anchor_checks = [{"step": 6, "passed": False, "position_error_m": 0.007}]
                return state

        env = TrackingEnvironment()
        result = run_episode(env, dict(mode="astra_rtc", horizon=8, action_dim=2,
            stride=4, delay=1, seed=0, max_steps=20), 0, 0)
        self.assertEqual(result["anchor_checks"], env.anchor_checks)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 11)

    def test_mismatched_prefix_rejected_before_advancing(self):
        q = RTCQueue(8,2,4,1)
        q.accept(dict(observed_step=0, last_step=12, window=np.zeros((8,2))))
        with self.assertRaises(ValueError):
            q.accept(dict(observed_step=4,last_step=12,window=np.ones((8,2))))
        self.assertEqual(q.step, 4)


if __name__ == "__main__":
    unittest.main()
