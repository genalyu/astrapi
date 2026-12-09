# N0-VTLA simulation policies

Use the N0-VTLA environment with its patched Transformers, tokenizer and DINOv2 backbone. Put the N0 repository and AstraPi src on PYTHONPATH. The simulator environment uses pyzmq, msgpack, Pillow, NumPy and PyTorch.

    python examples/n0vtla/serve.py --config sim_single_arm_tactile --ckpt /path/to/n0_VTLA_insert_hole --addr tcp://127.0.0.1:19556

For NeoSim use sim_dual_arm_tactile and n0_VTLA_dual_bowl_place_stack. Supply --astra-socket and set ASTRAPI_N0_MODE=astra_n0 on the simulator host to use Astra. Default mode is n0. Set ASTRAPI_N0_ADDR to override the client endpoint. Place AstraPiN0 in the simulator policy directory. From its configured environment run:

    python scripts/eval_policy.py insert_hole demo AstraPiN0/insert --headless --start_seed 101 --max_seed 101 --total_num 1
    python scripts/eval_policy.py dual_bowl_place_stack demo AstraPiN0/bowls --headless --start_seed 101 --max_seed 101 --total_num 1

N0 receives the instruction, joints, head and wrist views, and current and episode-initial finger tactile images. Astra receives the instruction, cameras and joint state and supplies timestamped absolute joint targets. The N0 sampler fixes these coordinates during denoising. The simulation client executes all 50 single-arm or 16 dual-arm actions at two physics ticks per action. Success comes from the simulator. This client has zero committed overlap. For an RTC caller, TactileJointPolicy.window accepts a committed prefix and chunk-relative target rows.
