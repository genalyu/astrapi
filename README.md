# AstraPi

AstraPi runs a chunked flow policy against a task adapter. It can sample plain π actions, condition a new chunk on already committed commands, or also condition on sparse future actions derived from Astra waypoints. The `astrapi` executable owns the episode clock and dispatch queue. The adapter owns observations, action units, the controller, success detection, and any pose-to-action conversion.

## Install

Use a dedicated Python 3.11 environment and a compatible NVIDIA driver. Clone this repository on the inference server. For the supplied LIBERO experiment:

```sh
git clone https://github.com/genalyu/astrapi.git
cd astrapi
python3.11 -m venv .venv
. .venv/bin/activate
pip install '.[pi,libero]'
astrapi-patch-transformers
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
git -C ../LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
export LIBERO_ROOT="$(cd ../LIBERO && pwd)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl JAX_PLATFORMS=cpu
```

The patch command installs five bundled inference files into Transformers 4.53.2 in that environment. PyTorch runs on CUDA. JAX supplies the model's support utilities. The LIBERO checkout supplies its Python environment code, assets and trusted benchmark initial states. The repository contains neither weights nor benchmark data.

## LIBERO

The adapter uses the 10-step π0.5 LIBERO checkpoint with two RGB views, 8 observed coordinates and 7 OSC commands. The tested PyTorch conversion is `sunshk/pi05_libero_pytorch` at Hugging Face revision `7f62302dc2543281ff4626cf12bb484111b7ed7d`. Prepare its files:

```sh
export ASTRAPI_CHECKPOINT="$PWD/../pi05_libero_weights"
mkdir -p "$ASTRAPI_CHECKPOINT"
base=https://huggingface.co/sunshk/pi05_libero_pytorch/resolve/7f62302dc2543281ff4626cf12bb484111b7ed7d
for file in model.safetensors tokenizer.model; do
  curl -fL --retry 3 "$base/$file" -o "$ASTRAPI_CHECKPOINT/$file"
done
curl -fL "$base/assets/physical-intelligence/libero/norm_stats.json" -o "$ASTRAPI_CHECKPOINT/norm_stats.json"
(cd "$ASTRAPI_CHECKPOINT" && echo '407770ab14fd23bc79c4ae3dde42bf67da3847ed51a54a73fe6fc28da5a14b74  model.safetensors' | sha256sum -c -)
mkdir -p results
astrapi configs/libero.json --mode pi --output results/pi.jsonl
astrapi configs/libero.json --mode rtc --output results/rtc.jsonl
astrapi configs/libero.json --mode astra_rtc --output results/astra.jsonl
```

`astra_rtc` additionally requires an authenticated Codex CLI with access to the configured Astra model. Each planning request sends the task, TCP state and two current images to that backend. The other modes run locally after installation. The JSON config selects suite, tasks, initial-state count, seed, horizon, stride, committed delay and step limit. Match the horizon and transforms to the checkpoint.

The LIBERO π window and RTC queue use the same seven fields as an Astra waypoint: world TCP XYZ in metres, world rotation vector in radians, and gripper command (−1 open, +1 close). Each row describes the target after its action. The adapter converts native joint targets by forward kinematics or integrates native OSC increments from the observed pose. At constrained indices it preserves the original Astra values exactly. RTC retains both the committed world targets and their corresponding native rows for the next sampling call. The execution controller receives world targets. The separate Astra direct-action baseline continues to send native OSC commands.

RTC commits a prefix before the next sample. In LIBERO the Astra waypoint time is a one-based global action index. Each constrained window calls the action model once. The joint model inpaints IK solutions for the requested TCP poses during the flow. The OSC model projects each clean action estimate onto cumulative translation and rotation endpoints. The controller uses live TCP feedback as the deadline approaches. At the scheduled tick the adapter measures position and rotation error, records the result in `anchor_checks`, and continues execution even when the measured error exceeds tolerance. Defaults are 0.005 metres and 0.05236 radians; configure `position_tolerance_m` and `orientation_tolerance_rad` as needed. The gripper field commands opening or closing. Contacts, controller limits and infeasible timing can prevent arrival. Task completion comes from the simulator.

If Astra is authenticated on a separate machine, run the bundled stdio worker there. An example with the inference server configured as the SSH alias `gpu`:

```sh
python -m astrapi.astra_worker ssh -T gpu '/path/to/venv/bin/python -m astrapi.astra_worker --listen /private/runtime/astra.sock'
```

Set `ASTRAPI_ASTRA_SOCKET=/private/runtime/astra.sock` on the inference server. The runtime directory must already exist. This transfers planning inputs over SSH and keeps login credentials on the worker. Simulation and π inference still run on the inference GPU.

For the hard-task comparison, `configs/libero_long.json` screens all ten LIBERO-Long tasks, and `configs/libero90_challenge.json` selects eight LIBERO-90 tasks. Both use 520 steps. `initial_state_start` selects the first benchmark initial-state index. The challenge config also enables `stage_instructions`: Astra writes a phase instruction up to each scheduled waypoint, and π receives the instruction for the first uncommitted step. Set `skill_phrasing` to request a single task-style instruction across the approach, grasp, transport and release phases of an object-level skill. All modes use the same simulator success predicate, checkpoint and cameras.

## Use another task or robot

Set `adapter` in a JSON config to `your_module:YourAdapter`. Its constructor takes the config. Provide:

- `reset(task, episode, seed) -> (state, sensors)` and `step(action) -> (state, sensors, success)`. Return observation snapshots suitable for concurrent inference.
- `window(state, sensors, local_targets, committed) -> actions`, shaped `[horizon, action_dim]`. Use `astrapi.rolling.sample_window` with a compatible PyTorch policy and suitable input/output transforms. Preserve the committed commands exactly on output.
- `plan(state, sensors, meta, turn) -> (guide, targets)` for Astra mode. Global action steps start at one. Targets are keyed by global step and interpreted by the adapter. Return `{"status":"move"}` with future targets or `{"status":"done"}` with an empty mapping. The adapter may call its planner through `astrapi.astra.request` or another backend.
- `close()` releases the environment. Hardware adapters own actuator limits, feedback checks and stop behavior.

The same executable runs all modes. A custom simulator or robot only needs its own adapter dependencies and model assets.

## Upstream

The π model, preprocessing and inference transforms are derived from [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi). Source copyright notices and the Apache-2.0 license are retained. The bundled model patches include Hugging Face Transformers code. LIBERO and checkpoint assets are distributed by their respective projects.

## Additional inference entry points

- For direct numeric Astra control, set `LIBERO_ROOT` and `ASTRAPI_ASTRA_SOCKET`, then run `python -m astrapi.libero_direct results/direct --suite libero_goal --task 8 --initial 0 --budget 300`. Use a fresh output directory for each run.
- For frozen π0.5 base, set `PI05_BASE_CHECKPOINT` to the converted base checkpoint directory and `PALIGEMMA_TOKENIZER` to the tokenizer file. Run `astrapi configs/libero_pi05_base.json` using the same LIBERO setup above.
- To use Qwen4-Max as the LIBERO planner, set `planner_model` to `qwen4-max` in an `astra_rtc` config and provide `DASHSCOPE_API_KEY` in the environment.
- For N0-VTLA on UniVTAC and NeoSim, see the [simulation setup and calibration instructions](examples/n0vtla/README.md).

For the Franka base policy, `configs/libero_goal_bowl_joint_anchors.json` runs LIBERO-Goal task 8 with initial state 0 and seed 7. Set the same checkpoint, tokenizer, LIBERO and Astra worker environment variables as for the base policy, then run `astrapi configs/libero_goal_bowl_joint_anchors.json`. With `astra_anchor_space: franka_joint`, Astra observes the current joints and returns seven absolute joint angles in radians plus gripper closure (0 open, 1 closed). The policy conditions directly on those rows. Forward kinematics supplies world TCP targets to the existing LIBERO OSC executor; measured anchor errors refer to TCP tracking.
