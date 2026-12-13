# AstraPi

Hierarchical inference with Astra, Qwen Max or Qwen3.8-27B and separately trained π0.5 or N0-VTLA policies. The only training path updates the complete Qwen3.8-27B policy by GRPO against frozen π0.5 in LIBERO-Goal.

## Inference

Use a dedicated Python environment for each lower policy. Install the π environment with `pip install -e '.[pi,libero]'`, then run `astrapi-patch-transformers` inside that environment. Set `LIBERO_ROOT` to the LIBERO checkout and `ASTRAPI_CHECKPOINT` to a π0.5 LIBERO directory with model.safetensors, tokenizer.model and norm_stats.json.

```bash
astrapi --planner qwen38 --task 2 --index 0 --seed 7
```

- `astra` uses an authenticated Codex Astra worker, optionally via ASTRA_SOCKET.
- `max` uses the DashScope API with DASHSCOPE_API_KEY.
- `qwen38` uses a local OpenAI-compatible QWEN38_ENDPOINT with JSON schema support, QWEN38_MODEL and optional QWEN38_API_KEY.
- `pi` runs the frozen policy alone. See [VTLA serving](examples/n0vtla/README.md) for the tactile policy.

LIBERO uses external and wrist RGB, task, observed TCP and execution history. The planner returns a nonempty sequence of relative base-frame TCP poses in cm, fixed-axis RPY radians and jaw width change in cm. A positive width delta opens, a negative one closes and zero holds. The executor tries 5 through 50 ticks in increments of 5, executes an accepted window in full, and records measured arrival. If all candidates fail, π supplies five unconditioned actions before replanning. The denoising gain defaults to 0.5.

Each environment uses a dedicated planner replica with one request in flight. The simulator keeps executing π while the planner works. It paces commands against the environment control clock and records wall time, including any overruns. Complete replies enter only at segment boundaries. Deltas are decoded at the request pose. Measured path crossings remove passed anchors. A reply older than 50 ticks after more than three position tolerances of displacement is discarded, as are conflicting delayed grasp or release actions. Pending terminal requests cannot contribute decisions to another episode.

The training trace includes only plans that actually drove actions, through their last executed row. An unguided trajectory still contributes its task outcome to group normalization. Its response loss is zero. Start with an empty run directory when switching execution protocols.

## Full-parameter GRPO

Use separate training and rollout environments with the grpo extra. Keep the simulator on the π environment. Run one rank per trajectory with a shared private cluster token and TLS certificates. Set CLUSTER_DIR to the directory containing token, server.crt and server.key. The certificates must cover the private addresses TRAIN_HOST, ROLLOUT_HOST and SIM_HOST. Set MODEL to a local Qwen3.8-27B checkpoint on both upper-policy nodes. The workers use authenticated JSON over TLS.

1. On the rollout host, start eight `astrapi-rollout` processes with RANK 0–7 and one visible GPU each.
2. On the simulator host, start eight `astrapi-sim` processes with RANK 0–7 and GPU index rank modulo four.
3. On the training host, start `astrapi-weights` and set RUN_DIR to SSD storage, COS_ROOT to a mounted project archive, WANDB_RUN_ID to a fresh run ID, and WANDB_API_KEY via the environment. Launch `torchrun --standalone --nproc-per-node=8 -m astrapi.grpo.train`. Set GROUPS_TO_RUN for the sampling budget.

Each group shares an initial state and π seed. Sampling uses independent seeds, temperature 0.8, top-p 0.95 and disabled thinking. Only sampled response tokens enter the clipped objective. Replay uses the recorded nucleus support. Rewards are success × (1 − 0.2 × ticks / 300). Normalize within each group using a population standard deviation floored at 0.05. Constant groups make no optimizer update.

Weights are exported in BF16 safetensors shards for rollout refresh. Verified episode records and policy weights move from SSD to COS. Shards contain model parameters, not optimizer state. These exports support inference with the matching base architecture and processor. Use a fresh run directory for a new job.

The episode grouping and response masking follow [PEAR](https://github.com/mit-han-lab/pear/blob/dfcd6610/pear/agent_loop/agent_loop.py) concepts. The group advantage and clipped objective follow [verl](https://github.com/volcengine/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/trainer/ppo/core_algos.py), implemented with PyTorch FSDP2.

### Anchor delivery

Qwen inference and GRPO use streaming anchors by default. Set
`ASTRAPI_STREAM_ANCHORS=0` on both the simulator and trainer before launch
to wait for the full route. Set it to `1` to stream again. Use a fresh
episode cache when changing modes. The standalone inference CLI also accepts
`--stream-anchors` and `--no-stream-anchors`. Streaming requires an
OpenAI-compatible SSE endpoint. The Astra CLI bridge only returns complete
routes. In both modes π continues executing while planning is in flight.
