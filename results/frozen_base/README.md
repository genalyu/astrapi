# Frozen base evaluations

LIBERO used the converted official pi05_base checkpoint, its bundled Franka normalization asset and a shared PaliGemma tokenizer. The model file SHA-256 was 7ed2fb2f91b084efc387022383035f6908aa620f6bfa0da52204a4e52e7851b6. The evaluation used the Franka joint interface, with seven relative-to-observation joint coordinates and an absolute gripper coordinate. At execution a local Jacobian translates joint target error to a bounded OSC pose command. For planner-guided sampling a damped pseudoinverse translates world-pose corrections back to joint targets. These are adapter choices for transferring the base policy to LIBERO. No LIBERO policy weights or LIBERO normalization file were loaded.

All 47 LIBERO episodes used seed 7, horizon 50, stride 5, and the original simulator success predicate. RTC variants committed one action. The list preserves the original 21 tasks, 27 scene/initial-state pairs, and the historical model/variant screening assignments. Duplicate plain-policy installation checks were counted once. The two Qwen comparisons used Long task 8 states 2 and 6. The ten Astra episodes include two extra configuration variants. Per-mode denominators differ. All 47 runs reached their action limit (300 for Goal, 520 for Long and LIBERO-90). An early file-descriptor limit interruption was resumed at the first unfinished episode. There are 47 unique run keys.

| LIBERO suite | Plain base | Base + RTC | Astra + base | Qwen4-Max + base |
|---|---:|---:|---:|---:|
| Goal | 0/3 | 0/3 | 0/3 | |
| Long | 0/16 | 0/2 | 0/3 | 0/2 |
| LIBERO-90 | 0/8 | 0/3 | 0/4 | |

UniVTAC and NeoSim use the identical NeoteAI/n0-vtla-base checkpoint, revision efce64fbec32cdf7e951480adcab3c05e9dc18b4, model SHA-256 4aafb1da22a2671e637884d175ddc1569344ac5fd2dde8b53f3a34720533051c. All weights were frozen. Each task used one demonstration to derive preprocessing quantiles, with calibration inputs insert_hole/demo/hdf5/0.hdf5 and dual_bowl_place_stack/collect_force_nodepth/hdf5/0.hdf5 respectively. The two norm JSON files in this directory capture the exact calibration. Each arm uses absolute Cartesian XYZ, the first two rotation-matrix columns and gripper opening. The simulator applies IK. Trials use initial seed 101 and policy RNG seed 101. Both modes execute the entire 50-action chunk. The Astra planner receives visual observations and predicts timestamped EEF targets. Success is evaluated by the simulator.

UniVTAC insert_hole terminated at action 101 for both policies. The simulator measured in-hand displacements of 0.04274 m (plain) and 0.04474 m (Astra), both exceeding the 0.04 m early-stop threshold.

NeoSim dual_bowl_place_stack reached its 2,800-action budget in both seed-101 episodes. The per-episode records include failed IK solves over 5,600 arm targets. One Astra simulator launch stalled during reset, before its first policy action. The recorded Astra episode restarted from seed 101. Both completed episodes used the same config, weights and success check.
