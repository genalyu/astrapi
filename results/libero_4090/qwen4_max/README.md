# Qwen4-Max planner on the two paired moka-pot episodes

The target task and initial states were selected from the previously recorded AstraPi wins. Each completed episode used the existing π0.5 checkpoint, seed 7, horizon 10, stride 5, one committed step, anchor gain 0.2 and object-level stage instructions. The simulator judged completion. Qwen4-Max received two images, the existing planner prompt and the same waypoint schema. DashScope thinking was disabled.

| Initial state | Plain π | RTC-only π | Astra+π | Qwen4-Max+π | Qwen replies |
|---|---|---|---|---|---|
| 2 | timeout at 520 | timeout at 520 | success at 388 | success at 376 | 6 |
| 6 | timeout at 520 | timeout at 520 | success at 470 | success at 392 | 7 |

The baselines are historical paired runs. Counts include completed background calls during shutdown. A preliminary JSON-object-format run on state 2 stopped on a malformed planner reply. Both reported runs used strict JSON Schema from reset. Set DASHSCOPE_API_KEY in the inference process environment, then pass state2.json or state6.json to the astrapi CLI.
