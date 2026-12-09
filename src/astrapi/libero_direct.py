"""Execute Astra numeric OSC commands directly in LIBERO."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from astrapi.adapters.libero import LiberoAdapter
from astrapi.astra import request


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False)+"\n")


def commands(endpoint, task, state, sensors, scale, step, remaining, previous):
    images = []
    for key in ("observation/image","observation/wrist_image"):
        buf = io.BytesIO()
        Image.fromarray(sensors[key]).save(buf, "JPEG", quality=90)
        images.append(base64.b64encode(buf.getvalue()).decode())
    vector = dict(type="array",items=dict(type="number"),minItems=7,maxItems=7)
    item = dict(type="object",properties=dict(action=vector,repeat=dict(type="integer")),
                required=["action","repeat"],additionalProperties=False)
    schema = dict(type="object",properties=dict(moves=dict(type="array",items=item)),
                  required=["moves"],additionalProperties=False)
    prompt = (f"Control a simulated Franka Panda to {task}. Images are external then wrist camera. "
              f"Step {step}. Current world TCP xyz metres, axis-angle radians and finger qpos metres: {state.tolist()}. "
              f"Previous observation and executed moves: {json.dumps(previous)}. "
              "Output actual LIBERO OSC actions, values in [-1,1], in order: world translation dx,dy,dz, "
              "world rotation increments rx,ry,rz, gripper (-1 open, +1 close). "
              f"A unit action sets a relative goal scaled by {scale.tolist()}. Tracking is dynamic. "
              f"Choose a sequence of action vectors and positive integer repeat counts totaling 1 to {remaining} ticks. "
              "You can request a fresh observation sooner by returning fewer ticks. Use closed-loop feedback "
              "at contact. Avoid large repeated commands when close to a target. No external waypoint follower.")
    reply = request(endpoint,dict(prompt=prompt,schema=schema,images=images))
    moves = reply["moves"]
    total = 0
    for move in moves:
        a, n = np.asarray(move["action"],dtype=float), move["repeat"]
        if a.shape != (7,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1 or type(n) is not int or n < 1:
            raise ValueError("Invalid numeric OSC action or repeat count")
        total += n
    if not 1 <= total <= remaining:
        raise ValueError(f"Requested {total} ticks, allowed 1 to {remaining}")
    return moves


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--suite",required=True)
    p.add_argument("--task",required=True,type=int)
    p.add_argument("--initial",type=int,default=0)
    p.add_argument("--budget",type=int,required=True)
    p.add_argument("--chunk",type=int,default=40)
    args=p.parse_args()
    if args.budget < 1 or args.chunk < 1 or args.initial < 0:
        p.error("budget and chunk must be positive, initial state must be nonnegative")
    args.output.mkdir(parents=True,exist_ok=True)
    trace=args.output/"actions.jsonl"
    if trace.exists():
        raise FileExistsError(trace)
    adapter=LiberoAdapter(dict(suite=args.suite,mode="astra_direct",libero_root=os.environ["LIBERO_ROOT"]))
    calls=step=0
    previous=None
    try:
        state,sensors=adapter.reset(args.task,args.initial,7)
        success=False
        start=time.monotonic()
        while not success and step < args.budget:
            observed=step
            before=state.tolist()
            duration=min(args.chunk,args.budget-step)
            for attempt in range(3):
                calls+=1
                try:
                    moves=commands(os.environ["ASTRAPI_ASTRA_SOCKET"],adapter.prompt,state,sensors,
                                   adapter.scale,step,duration,previous)
                    break
                except (ValueError,KeyError,TypeError) as exc:
                    append(trace,dict(observed_step=step,call=calls,error=str(exc)))
                    if attempt==2: raise
            executed=[]
            for move in moves:
                count=0
                for _ in range(move["repeat"]):
                    state,sensors,success=adapter.step(np.asarray(move["action"]))
                    step+=1
                    count+=1
                    if success: break
                executed.append(dict(action=move["action"],repeat=count))
                if success: break
            previous=dict(state=before,moves=executed)
            append(trace,dict(call=calls,observed_step=observed,state=before,moves=moves,
                              executed=executed,step=step,after=state.tolist(),success=bool(success)))
        append(args.output/"result.jsonl",dict(suite=args.suite,task=args.task,instruction=adapter.prompt,
               initial=args.initial,seed=7,mode="astra_direct",model="gpt-6.2-astra",steps=step,
               calls=calls,success=bool(success),seconds=round(time.monotonic()-start,2)))
    finally:
        adapter.close()


if __name__=="__main__":
    main()
