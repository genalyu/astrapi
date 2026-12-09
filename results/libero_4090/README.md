# Paired LIBERO runs on one RTX 4090

On LIBERO-Long task 8, **put both moka pots on the stove**, the full AstraPi configuration completed two initial states where both baseline policies reached the 520-action limit. Initial state 2 was selected after baseline screening. Initial state 6 was chosen as a follow-up before its outcomes were known. These are individual paired episodes.

| Initial state | Plain π | π with RTC | AstraPi with stage instructions and pose targets |
|---|---|---|---|
| 2 | timeout, 520 actions | timeout, 520 actions | success, 388 actions, 102.22 s |
| 6 | timeout, 520 actions | timeout, 520 actions | success, 470 actions, 113.19 s |

An additional run on state 2 used pose targets and RTC with the original task instruction throughout. Its result was **success at 502 actions** (118.015 s). Each Astra run requested fresh plans, so this is a single variant trial, not a controlled replay of identical numeric targets.

## Protocol

All modes used the same LIBERO π0.5 checkpoint, 10-action horizon, stride 5, seed 7, two RGB views, controller state and benchmark initial-state file. The paired modes used the same action budget and simulator success predicate. The environment was seeded with 7; the policy RNG was seeded with 7 plus the initial-state index. RTC committed one queued step during inference. For the moka pot runs Astra planned sparse world poses and their scheduled indices. The adapter blended 20% of the selected OSC command correction into the nominal command and used hard flow inpainting. Stage instructions used object-level skill wording. No model weights were updated.

The LIBERO simulator and π shared GPU 0. An authenticated Codex worker invoked GPT-6.2-Astra with low reasoning effort over the SSH relay. Wall times include remote planning waits and shutdown of running planners, and exclude environment reset and model loading. In the three goal-task modes, total card memory sampled at 0.5 s intervals peaked at 8,575 MiB per mode. Those samples include other baseline desktop GPU usage.

## Selection and negative results

- Three LIBERO-Goal tasks (0, 5, 8) each used initial state 0. Plain π and RTC each succeeded 3/3. AstraPi with full-strength pose guidance succeeded 2/3. A separate clean-install rerun of plain π reproduced the same three successes and step counts.
- All ten LIBERO-Long tasks succeeded with plain π on initial state 0.
- Eight LIBERO-90 tasks (3, 4, 5, 21, 23, 74, 75, 87) were screened. All eight plain π runs timed out. The first failing task from each manipulation group (3, 21, 74) was run with RTC and with 20% corrections plus stage instructions. Both modes timed out on all three. Task 23 was also tried with object-level skill wording and timed out. No positive case was found in these four paired LIBERO-90 tasks.
- The longest successful initial LIBERO-Long baseline was task 8 (426 actions). On five further initial states, plain π succeeded on 1, 3, 4 and 5 and timed out on 2. The follow-up on state 6 used the same full configuration as state 2. Performance across untested initial states remains open.

## Reproduce

Follow the repository installation instructions, set the LIBERO and checkpoint paths, and configure an Astra worker. From the repository root run:

```sh
for mode in pi rtc astra_rtc; do
  astrapi results/libero_4090/moka_state2.json --mode "$mode" --output "state2-$mode.jsonl"
  astrapi results/libero_4090/moka_state6.json --mode "$mode" --output "state6-$mode.jsonl"
done
astrapi results/libero_4090/moka_state2_pose_only.json --output state2-pose-only.jsonl
```

[All 48 completed episodes](episodes.jsonl) include screening, clean-environment reruns, selected pairs and the pose-only variant. [LIBERO-90 paired configuration](challenge90_paired.json) and [dual-drawer configuration](challenge90_drawers.json) preserve the tested variants. The simulator commit and checkpoint revision are listed in the repository README. Fresh Astra responses and asynchronous arrival times can vary.
