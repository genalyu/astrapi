"""Inference-only checkpoint loader and simulation ZMQ transport."""
import io
import json
from pathlib import Path

import msgpack
import numpy as np
from PIL import Image
from safetensors.torch import load_model
import zmq

from n0vtla import transforms as T
from n0vtla.models.tokenizer import PaligemmaTokenizer
from n0vtla.models_pytorch.n0vtla_policy import N0VTLAConfig, N0VTLAPolicy
from n0vtla.policies import flexiv_policy as F
from n0vtla.policies.policy import Policy
from n0vtla.shared.normalize import load


def load_policy(directory, name):
    directory = Path(directory)
    info = json.loads((directory / "config.json").read_text())
    if info["config_name"] != name:
        raise ValueError("Checkpoint and task config disagree")
    keys = ("pi05", "action_dim", "action_horizon", "tactile_predictor_enabled", "tactile_mode",
            "n_latent", "predictor_arch", "z_gate_zero_init", "action_expert_variant", "paligemma_variant")
    views = tuple(info["tactile_image_keys"])
    cfg = N0VTLAConfig(**{k: info[k] for k in keys}, tactile_image_keys=views, pytorch_compile_mode=None)
    model = N0VTLAPolicy(cfg)
    load_model(model, str(directory / "model.safetensors"), strict=True)
    model.eval().requires_grad_(False)
    dim = info["raw_action_dim"]
    mask = T.make_bool_mask(*([7, -1] * (dim // 8)))
    stats = load(directory / "assets" / info["norm_stats_asset_id"])
    policy = Policy(model, pytorch_device="cuda", is_pytorch=True,
                    transforms=[F.FlexivTactileInputs(), T.DeltaActions(mask), T.Normalize(stats, use_quantiles=True),
                                T.ResizeImages(224,224), T.TokenizePrompt(PaligemmaTokenizer(cfg.max_token_len),
                                discrete_state_input=True), T.PadStatesAndActions(cfg.action_dim)],
                    output_transforms=[T.Unnormalize(stats, use_quantiles=True), T.AbsoluteActions(mask), F.FlexivJointOutputs(dim)])
    return policy, dim, views


def serve(policy, addr, views, dim):
    def image(msg, key):
        return np.asarray(Image.open(io.BytesIO(msg["observation/" + key])).convert("RGB"))
    cams = [("cam_high","image"), ("cam_left_wrist","wrist_image")]
    tactile = ["left_tactile","right_tactile"]
    if dim == 16:
        cams.append(("cam_right_wrist","secondary_image"))
        tactile.extend(["left_b_tactile","right_b_tactile"])
    baseline = None
    with zmq.Context() as context, context.socket(zmq.REP) as sock:
        sock.bind(addr)
        print("ready", addr, dim, flush=True)
        while True:
            msg = msgpack.unpackb(sock.recv(), raw=False)
            try:
                if msg["cmd"] == "reset":
                    policy.reset(msg.get("mode", "n0"))
                    baseline = None
                    reply = dict(status="ok")
                elif msg["cmd"] == "predict":
                    current = {v:image(msg,k) for v,k in zip(views,tactile,strict=True)}
                    if baseline is None:
                        baseline = current
                    data = dict(state=np.asarray(msg["state"],dtype=np.float32),prompt=msg["prompt"],
                                images={v:image(msg,k) for v,k in cams},
                                tactile={v:np.stack([baseline[v],cur]) for v,cur in current.items()})
                    actions = policy.infer(data)["actions"]
                    reply = dict(status="ok",actions=actions.tolist())
                else:
                    raise ValueError("Unknown command")
            except Exception as exc:
                print(repr(exc), flush=True)
                reply = dict(status="error",message=str(exc))
            sock.send(msgpack.packb(reply,use_bin_type=True))
