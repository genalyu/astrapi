"""AstraPi sampling window for the released N0-VTLA tactile joint policies."""
import numpy as np
import torch
import jax

from n0vtla.models.model import Observation
from astrapi.models_pytorch.astra_guidance import guided_sample
from astrapi.rolling import sample_window


class TactileJointPolicy:
    def __init__(self, native_policy, action_dim):
        self.native = native_policy
        self.model = native_policy._model
        self.horizon = self.model.config.action_horizon
        self.action_dim = action_dim
        if (self.horizon, action_dim) not in ((50, 8), (16, 16), (50,10), (50,20)):
            raise ValueError("Expected the released single-arm or dual-arm joint policy")

    def window(self, state, sensors, targets, committed, *, noise=None):
        observation = dict(sensors, state=state)
        return sample_window(self, observation, self.horizon, self.action_dim,
                             targets, committed, noise=noise)

    @torch.no_grad()
    def infer(self, observation, *, noise=None):
        if "astra_guide" not in observation:
            return self.native.infer(observation, noise=noise)
        data = dict(observation)
        guide = data.pop("astra_guide")
        data["actions"] = guide["action"].copy()
        inputs = self.native._input_transform(jax.tree.map(lambda v: v, data))
        device = self.native._pytorch_device
        tensor = lambda v: torch.as_tensor(np.array(v), device=device).unsqueeze(0)
        target = tensor(inputs.pop("actions"))
        mask = tensor(np.pad(guide["mask"], ((0, 0), (0, target.shape[-1] - self.action_dim))))
        obs = Observation.from_dict(jax.tree.map(tensor, inputs))
        model = self.model
        images, image_masks, tokens, token_masks, state, _ = model._preprocess_observation(obs, train=False)
        context, _, prefix_mask, _, cache = model._prefix_forward(images, image_masks, tokens, token_masks, use_cache=True)
        z, g, _ = model._compute_z(context, prefix_mask)
        z = model.z_proj(z).to(model.action_in_proj.weight.dtype)
        g_mask = getattr(model, "_last_g_mask", None)

        def velocity(x, t):
            return model._denoise_step_with_z(state, prefix_mask, cache, x, t, z, g=g, g_mask=g_mask)

        eps = model.sample_noise(target.shape, device) if noise is None else tensor(noise)
        sampled = guided_sample(eps, velocity, self.native._sample_kwargs.get("num_steps", 10),
                                (target, mask, "hard", 1.0, None))
        return self.native._output_transform(dict(state=inputs["state"], actions=sampled[0].cpu().numpy()))
