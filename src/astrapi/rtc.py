"""Action queue protocol shared by simulator and hardware clients (NumPy only)."""
import numpy as np


class RTCQueue:
    def __init__(self, horizon, action_dim, stride, delay):
        if not (0 <= delay < stride <= horizon and delay <= horizon - stride and action_dim > 0):
            raise ValueError("Invalid horizon, action dimension, stride or RTC delay")
        self.horizon = horizon
        self.action_dim = action_dim
        self.stride = stride
        self.delay = delay
        self.step = 0
        self.tail = np.empty((0, action_dim))

    def committed(self):
        return self.tail[:self.delay].copy()

    def accept(self, reply):
        """After dispatching committed(), return fresh rows up to the next observation."""
        chunk = np.asarray(reply["window"], dtype=float)
        prefix = self.committed()
        if (reply["observed_step"] != self.step or chunk.shape != (self.horizon, self.action_dim)
                or not np.isfinite(chunk).all() or not np.array_equal(chunk[:len(prefix)], prefix)):
            raise ValueError("Window or committed prefix mismatch")
        available = min(self.horizon, reply["last_step"] - self.step)
        count = min(self.stride, available)
        if count <= len(prefix):
            raise ValueError("No fresh actions")
        self.tail = chunk[count:available].copy()
        self.step += count
        return chunk[len(prefix):count].copy()
