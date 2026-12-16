"""Optional Piper InferSystem client integration. Requires its client checkout."""

from Inference import InferenceClient
from Inference.async_worker import AsyncInferenceWorker
from Inference.action_smoothing import TemporalActionSmoother


class SlotClient(InferenceClient):
    completion = None
    slot = 0

    def _request(self, payload):
        if payload.get("cmd") == "predict_rtc":
            extra = payload["extra"]
            if self.completion is not None:
                extra["completed"] = self.completion
                extra["endpoint"] = payload["state"]
                self.completion = None
            self.source = extra["tick"]
        reply = super()._request(payload)
        self.slot = reply.get("anchor_slot", 0)
        if self.slot and not payload["rtc"]["prefix_length"] < self.slot <= 50:
            raise ValueError("endpoint outside mutable horizon")
        return reply


class SlotQueue(TemporalActionSmoother):
    client = None

    def integrate_chunk(self, actions_chunk, **kw):
        c = self.client
        if not c or not c.slot:
            return super().integrate_chunk(actions_chunk, **kw)
        latency = kw["latency_steps"]
        if latency >= c.slot:
            c.slot = 0
            return
        # The RTC prefix already contains the fused commands. Blending a second
        # time would move the constrained endpoint.
        blend = self._blend_enabled
        try:
            self._blend_enabled = False
            super().integrate_chunk(actions_chunk, **kw)
            c.completion = c.source
        finally:
            self._blend_enabled = blend


class SlotWorker(AsyncInferenceWorker):
    def run_once(self):
        self._smoother.client = self._client
        if (
            self._client.completion is not None
            and self._published_step_fn() < self._client.completion + self._client.slot
        ):
            return False
        return super().run_once()
