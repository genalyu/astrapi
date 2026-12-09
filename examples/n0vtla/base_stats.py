"""Derive canonical EEF inference scales from demonstration states; no model fitting."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def summarize(rows):
    lo, hi = np.quantile(rows, [0.01, 0.99], axis=0)
    fixed = np.ptp(rows, axis=0) < 1e-8
    return dict(mean=rows.mean(axis=0).tolist(), std=np.where(fixed,1,rows.std(axis=0)).tolist(),
                q01=np.where(fixed,-1,lo).tolist(), q99=np.where(fixed,1,hi).tolist())


def calibrate(paths):
    states, actions = [], []
    for path in paths:
        with h5py.File(path) as record:
            arms = []
            for key in ("embodiment", "embodiment_b"):
                if key not in record:
                    continue
                ee = record[key]["ee"][:]
                rot = Rotation.from_quat(ee[:, [4,5,6,3]]).as_matrix()
                arms.append(np.c_[ee[:,:3], rot[:,:,:2].transpose(0,2,1).reshape(-1,6),
                                  record[key]["joint"][:,7]])
        raw = np.concatenate(arms, axis=1)
        state = np.pad(raw, ((0,0),(0,32-raw.shape[1])))
        # Command labels use the following recorded pose, clamped at episode end.
        idx = np.minimum(np.arange(len(state))[:,None] + np.arange(1,51),len(state)-1)
        chunk = state[idx].copy()
        for arm in range(len(arms)):
            sl = slice(10*arm,10*arm+9)
            chunk[:,:,sl] -= state[:,None,sl]
        states.append(state)
        actions.append(chunk.reshape(-1,32))
    return {"norm_stats":{"state":summarize(np.concatenate(states)), "actions":summarize(np.concatenate(actions))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.records)))
