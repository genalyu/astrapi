"""Inference-only checkpoint loader and simulation ZMQ transport."""
import os
import io
import json
from pathlib import Path

import msgpack
import numpy as np
from PIL import Image
from safetensors.torch import load_model
import zmq
import torch

from n0vtla import transforms as T
from n0vtla.models.tokenizer import PaligemmaTokenizer
from n0vtla.models_pytorch.n0vtla_policy import N0VTLAConfig, N0VTLAPolicy
from n0vtla.policies import flexiv_policy as F
from n0vtla.policies.policy import Policy
from n0vtla.shared.normalize import load


def canonical_inputs(data):
    from n0vtla.policies.canonical_tactile_policy import CanonicalTactileInputs
    names = {"cam_high":"third_view", "cam_left_wrist":"left_wrist_view", "cam_right_wrist":"right_wrist_view"}
    state = np.asarray(data["state"])
    raw = {"observation.state": np.pad(state,(0,32-len(state))), "prompt":data["prompt"]}
    for k,v in data["images"].items():
        raw["observation.image."+names[k]] = v
    for k,v in data["tactile"].items():
        raw["observation.image."+k] = v
    if "actions" in data:
        raw["actions"] = np.pad(data["actions"],((0,0),(0,32-len(state))))
    return CanonicalTactileInputs(flip_wrist_180=False)(raw)


def load_policy(directory, name, stats_dir=None, arms=None):
    directory = Path(directory)
    if os.getenv("VTLA_DINO_PATH"):
        from n0vtla.models_pytorch.tactile_encoder import FrozenDINOv2TactileEncoder
        FrozenDINOv2TactileEncoder.BACKBONE_NAME = os.environ["VTLA_DINO_PATH"]
    if not (directory / "config.json").exists():
        # Official simulation checkpoints ship assets and use the runtime registry.
        from n0vtla.training.config import get_config
        from n0vtla.policies.policy_config import create_trained_policy
        cfg = get_config(name)
        width = getattr(cfg.data, "raw_action_dim", None)
        if width not in (8, 16):
            raise ValueError("Canonical EEF checkpoints require their config.json")
        policy = create_trained_policy(cfg, str(directory))
        policy._model.eval().requires_grad_(False)
        return policy, width, tuple(cfg.model.tactile_image_keys)
    info = json.loads((directory / "config.json").read_text())
    if info["config_name"] != name:
        raise ValueError("Checkpoint and task config disagree")
    keys = ("pi05", "action_dim", "action_horizon", "tactile_predictor_enabled", "tactile_mode",
            "n_latent", "predictor_arch", "z_gate_zero_init", "action_expert_variant", "paligemma_variant")
    views = tuple(info["tactile_image_keys"])
    cfg = N0VTLAConfig(**{k: info[k] for k in keys}, tactile_image_keys=views, pytorch_compile_mode=None)
    model = N0VTLAPolicy(cfg)
    weight_file = str(directory / "model.safetensors")
    if name == "vtla_tactile_posttrain":
        missing, unexpected = load_model(model, weight_file, strict=False)
        tied = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        if unexpected or set(missing) - {tied}:
            raise ValueError(f"Incompatible base checkpoint: {missing=}, {unexpected=}")
        if tied in missing:
            source = model.paligemma_with_expert.paligemma.lm_head.weight
            dest = model.get_parameter(tied)
            if source.data_ptr() != dest.data_ptr():
                with torch.no_grad():
                    dest.copy_(source)
    else:
        load_model(model, weight_file, strict=True)
    model.eval().requires_grad_(False)
    if name == "vtla_tactile_posttrain":
        if arms not in (1,2) or stats_dir is None:
            raise ValueError("Base EEF inference requires --arms and --stats")
        dim = arms * 10
        views = views[:arms*2]
        inputs = canonical_inputs
        mask = T.make_bool_mask(9,-1,9,-1,-12)
        stats = load(Path(stats_dir))
    else:
        dim = info["raw_action_dim"]
        inputs = F.FlexivTactileInputs()
        mask = T.make_bool_mask(*([7,-1] * (dim // 8)))
        stats = load(directory / "assets" / info["norm_stats_asset_id"])
    policy = Policy(model, pytorch_device="cuda", is_pytorch=True,
                    transforms=[inputs, T.DeltaActions(mask), T.Normalize(stats, use_quantiles=True),
                                T.ResizeImages(224,224), T.TokenizePrompt(PaligemmaTokenizer(cfg.max_token_len),
                                discrete_state_input=cfg.discrete_state_input), T.PadStatesAndActions(cfg.action_dim)],
                    output_transforms=[T.Unnormalize(stats, use_quantiles=True), T.AbsoluteActions(mask), F.FlexivJointOutputs(dim)])
    return policy, dim, views


def serve(policy, addr, views, dim):
    def image(msg, key):
        return np.asarray(Image.open(io.BytesIO(msg["observation/" + key])).convert("RGB"))
    cams = [("cam_high","image"), ("cam_left_wrist","wrist_image")]
    tactile = ["left_tactile","right_tactile"]
    if dim in (16,20):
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
                    if "policy_seed" in msg:
                        torch.manual_seed(int(msg["policy_seed"]))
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
