"""One isolated LIBERO process per trajectory lane, two lanes per simulation GPU."""

import os
from . import rpc
from ..adapters.libero import LiberoAdapter
from ..inference import run_episode, settings


def main():
    lane = int(os.environ["RANK"])
    adapter = LiberoAdapter(settings())

    def handle(step, task, index, seed, group):
        def plan(packet, turn):
            print(group, lane, turn, adapter.tick, flush=True)
            return rpc.call(
                os.environ["ROLLOUT_HOST"],
                24700 + lane,
                step=step,
                packet=packet,
                seed=(group * 8 + lane) * 1000 + turn,
            )

        return run_episode(adapter, task, index, seed, plan)

    try:
        rpc.serve(os.environ["SIM_HOST"], 24800 + lane, handle)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
