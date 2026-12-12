# Frozen N0-VTLA inference

Install the released n0vtla runtime in its own environment and install this project with the vtla extra. Supply a trained checkpoint including action statistics. For a canonical EEF checkpoint, supply its matching stats directory and arm count.

```bash
python examples/n0vtla/serve.py --config sim_single_arm_tactile --ckpt "$CHECKPOINT" --planner qwen38
```

The ZeroMQ endpoint defaults to tcp://127.0.0.1:5556. Reset with mode n0 for standalone inference or astra_n0 for planning with the selected provider. The native policy consumes its camera, tactile and state inputs. The planner sees RGB and state, returning absolute, timed joint or end-effector waypoints for the VTLA rolling window. This interface is separate from LIBERO TCP deltas.

For released simulation directories without config.json, use the native registry and set VTLA_ASSET_ID to the matching assets subdirectory. VTLA_DINO_PATH may point at a local DINOv2 backbone.
