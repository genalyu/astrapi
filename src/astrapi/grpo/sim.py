"""One isolated LIBERO process per trajectory lane, up to eight lanes per simulation GPU."""

import os
from . import rpc
from ..adapters.libero import LiberoAdapter
from ..async_control import PlanningLane
from ..inference import run_episode, settings


def main():
    lane = int(os.environ["RANK"])
    worker = PlanningLane()
    adapter = LiberoAdapter(settings())

    def handle(step, task, index, seed, group):
        def plan(packet, turn):
            return rpc.call(
                os.environ["ROLLOUT_HOST"],
                24700 + lane % int(os.getenv("ROLLOUT_REPLICAS", "4")),
                step=step,
                packet=packet,
                seed=(group * 8 + lane % 8) * 1000 + turn,
            )

        return run_episode(
            adapter, task, index, seed, plan, lane=worker, tag=f"{group}:{lane}:v{step}"
        )

    try:
        rpc.serve(os.environ["SIM_HOST"], 24800 + lane, handle)
    finally:
        worker.close()
        adapter.close()


if __name__ == "__main__":
    main()
