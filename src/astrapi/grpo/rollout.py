"""Independent rollout replicas; synchronise one validated model snapshot per node."""

import fcntl, hashlib, os, shutil
from pathlib import Path
import requests, torch, time
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import load_file
from . import rpc
from .policy import load
from .decode import Decoder


def refresh(model, version):
    started = time.monotonic()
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

            def fetch(name):
                sha = manifest[name]
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError(name)
                digest = hashlib.sha256()
                with (folder / name).open("wb") as f:
                    for block in get(name).iter_content(4 << 20):
                        digest.update(block)
                        f.write(block)
                if digest.hexdigest() != sha:
                    raise ValueError("weight digest mismatch")

            with ThreadPoolExecutor(6) as pool:
                list(pool.map(fetch, manifest))
            ready.touch()
            previous = folder.parent / str(version - 1)
            if previous.is_dir():
                shutil.rmtree(previous)
    downloaded = time.monotonic()
    params = dict(model.named_parameters())
    with torch.no_grad():
        for file in sorted(folder.glob("*.safetensors")):
            for name, tensor in load_file(file).items():
                params.pop(name).copy_(tensor, non_blocking=True)
    torch.cuda.synchronize()
    print(
        "refresh",
        version,
        downloaded - started,
        time.monotonic() - downloaded,
        flush=True,
    )
    if params:
        raise ValueError(f"Missing {len(params)} parameters")


def main():
    rank = int(os.environ["RANK"])
    proc, model = load(os.environ["MODEL"], "cuda:0")
    model.eval().requires_grad_(False)
    slots = int(os.getenv("ENV_COUNT", "16")) // int(os.getenv("ROLLOUT_REPLICAS", "4"))
    assert slots in (1, 2, 4, 6, 8)
    decoder = Decoder(proc, model, refresh, slots)
    rpc.serve(os.environ["ROLLOUT_HOST"], 24700 + rank, decoder.submit, workers=slots)


if __name__ == "__main__":
    main()
