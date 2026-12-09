# Direct Astra control in LIBERO

Four episodes used GPT-6.2-Astra, low reasoning effort, environment seed 7 and the same benchmark initial states and time limits as the frozen-base controls. The model received the task, two RGB views, TCP pose and finger positions, controller scale, and the previous observation state and executed commands. It returned seven normalized OSC command values and integer repeat counts. Each request could cover up to 40 control ticks. Commands were passed directly to the simulation. No policy checkpoint, waypoint follower, interpolation, or model training was used.

The four task/initial-state pairs were Goal 0/0, Goal 5/0, Goal 8/0 and Long 8/2. Success came from the simulator. The Goal 8 replay uses the recorded commands and reproduces the TCP/finger state at each observation boundary and termination at step 62. The overlay shows external/wrist images and the current raw action. Each task has one evaluation episode; the replay does not add a trial.

With LIBERO_ROOT, LIBERO_CONFIG_PATH and ASTRAPI_ASTRA_SOCKET configured, run:

    python -m astrapi.libero_direct output --suite libero_goal --task 8 --initial 0 --budget 300

See episodes.jsonl and the per-episode actions.jsonl files for all outputs.
