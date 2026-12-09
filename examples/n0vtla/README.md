# N0-VTLA simulation policies

Use the N0-VTLA environment with its patched Transformers, tokenizer and DINOv2 backbone. Put the N0 repository and AstraPi src on PYTHONPATH. The simulator environment uses pyzmq, msgpack, Pillow, NumPy and PyTorch.

    python examples/n0vtla/serve.py --config sim_single_arm_tactile --ckpt /path/to/n0_VTLA_insert_hole --addr tcp://127.0.0.1:19556

For NeoSim use sim_dual_arm_tactile and n0_VTLA_dual_bowl_place_stack. Supply --astra-socket and set ASTRAPI_N0_MODE=astra_n0 on the simulator host to use Astra. Default mode is n0. Set ASTRAPI_N0_ADDR to override the client endpoint. Place AstraPiN0 in the simulator policy directory. From its configured environment run:

    python scripts/eval_policy.py insert_hole demo AstraPiN0/insert --headless --start_seed 101 --max_seed 101 --total_num 1
    python scripts/eval_policy.py dual_bowl_place_stack demo AstraPiN0/bowls --headless --start_seed 101 --max_seed 101 --total_num 1

N0 receives the instruction, joints, head and wrist views, and current and episode-initial finger tactile images. Astra receives the instruction, cameras and joint state and supplies timestamped absolute joint targets. The N0 sampler fixes these coordinates during denoising. The simulation client executes all 50 single-arm or 16 dual-arm actions at two physics ticks per action. Success comes from the simulator. This client has zero committed overlap. For an RTC caller, TactileJointPolicy.window accepts a committed prefix and chunk-relative target rows.

## Frozen pretrained base

Use the same NeoteAI/n0-vtla-base checkpoint with both environments. The checkpoint config name is vtla_tactile_posttrain. In the commands below this name selects an architecture for inference. Loading disables gradients. This base uses two canonical end-effector slots of ten coordinates (XYZ, two rotation-matrix columns, gripper opening), and has a 50-action horizon on both environments. The client decodes poses, solves IK, and records failed IK solves.

Generate the inference normalization file separately for each embodiment. The stats script takes simulator HDF5 demonstrations and uses the following recorded pose as a command proxy. It computes quantiles on 50-step chunks relative to their observed pose. Capture the calibration file list when reporting results.

    python examples/n0vtla/base_stats.py /path/to/calibration.hdf5 > /path/to/stats/norm_stats.json
    python examples/n0vtla/serve.py --config vtla_tactile_posttrain --ckpt /path/to/n0-vtla-base --stats /path/to/stats --arms 1 --addr tcp://127.0.0.1:19556

Use --arms 2 and the dual-arm statistics for NeoSim. The simulator deploy configs are AstraPiN0/base_insert and AstraPiN0/base_bowls. ASTRAPI_N0_MODE selects n0 or astra_n0. ASTRAPI_POLICY_SEED defaults to 101 for these EEF configs. Set the environment seed with the benchmark arguments. The joint-action simulation checkpoints require their own deploy configs.

For the supplied simulator environments, pass `--stats examples/n0vtla/calibration/insert` or `--stats examples/n0vtla/calibration/bowls`. These EEF normalization presets were calculated with `base_stats.py` from one demonstration each, `insert_hole/demo/hdf5/0.hdf5` and `dual_bowl_place_stack/collect_force_nodepth/hdf5/0.hdf5`. Generate a new preset when changing the embodiment, coordinate convention or dataset.
