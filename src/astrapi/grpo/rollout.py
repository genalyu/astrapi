"""Independent rollout replicas; synchronise one validated model snapshot per node."""

import fcntl, hashlib, os, shutil
from pathlib import Path
import requests, torch
from safetensors.torch import load_file
from . import rpc
from .policy import load, sample


def refresh(model, version):
    base = Path(os.environ["CLUSTER_DIR"])
    folder = base / "active" / str(version)
    folder.mkdir(parents=True, exist_ok=True)

    def get(name):
        url = f"https://{os.environ['TRAIN_HOST']}:24689/export/{version}/{name}"
        r = requests.get(
            url,
            headers={"Authorization": rpc.key()},
            verify=str(base / "server.crt"),
            timeout=600,
            stream=True,
        )
        r.raise_for_status()
        return r

    with (base / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = folder / "ready"
        if not ready.exists():
            manifest = get("manifest.json").json()
            for name, sha in manifest.items():
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError(name)
                digest = hashlib.sha256()
                with (folder / name).open("wb") as f:
                    for block in get(name).iter_content(4 << 20):
                        digest.update(block)
                        f.write(block)
                if digest.hexdigest() != sha:
                    raise ValueError("weight digest mismatch")
            ready.touch()
            previous = folder.parent / str(version - 1)
            if previous.is_dir():
                shutil.rmtree(previous)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for file in sorted(folder.glob("*.safetensors")):
            for name, tensor in load_file(file).items():
                params.pop(name).copy_(tensor)
    if params:
        raise ValueError(f"Missing {len(params)} parameters")


def main():
    rank = int(os.environ["RANK"])
    proc, model = load(os.environ["MODEL"], "cuda:0")
    model.eval().requires_grad_(False)
    version = 0

    def handle(step, packet=None, seed=None):
        nonlocal version
        if step != version:
            if step < version:
                raise ValueError("stale rollout request")
            refresh(model, step)
            version = step
        if packet is None:
            return version
        import time

        start = time.monotonic()
        print("generating", rank, seed, time.time(), flush=True)
        result = sample(proc, model, packet, seed)
        print(
            "complete",
            rank,
            seed,
            time.time(),
            time.monotonic() - start,
            len(result["ids"]),
            flush=True,
        )
        return result

    rpc.serve(os.environ["ROLLOUT_HOST"], 24700 + rank, handle)


if __name__ == "__main__":
    main()
