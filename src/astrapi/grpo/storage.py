"""Export sharded training weights for generation and verify durable copies before eviction."""

import hashlib, json, os, shutil, time
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(source, dest, *, release=False):
    for attempt in range(6):
        try:
            checks = _verified_copy(source, dest)
            break
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    if release:
        for rel, sha in checks.items():
            path = source / rel
            if digest(path) == sha:
                path.unlink()


def _verified_copy(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    checks = {}
    from concurrent.futures import ThreadPoolExecutor

    def transfer(p):
        if not p.is_file() or p.is_symlink():
            return
        rel = str(p.relative_to(source))
        dst = dest / rel
        sha = digest(p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or digest(dst) != sha:
            shutil.copyfile(p, dst)
            if digest(dst) != sha:
                raise IOError(f"Archive verification failed: {rel}")
        checks[rel] = sha

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(transfer, sorted(source.rglob("*"))))
    if not checks:
        raise ValueError("Empty archive")
    marker = dest / "verified.json"
    marker.write_text(json.dumps(checks, sort_keys=True))
    if json.loads(marker.read_text()) != checks:
        raise IOError("Archive manifest mismatch")
    return checks


@torch.no_grad()
def export(policy, version):
    root = Path(os.environ["CLUSTER_DIR"]) / "export" / str(version)
    root.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank()
    weights = {}
    manifest = {}
    size = 0

    def flush():
        nonlocal size
        name = f"part-{rank:02d}{len(manifest):04d}.safetensors"
        save_file(weights, root / name)
        manifest[name] = digest(root / name)
        weights.clear()
        size = 0

    owner = 0
    sizes = [0] * dist.get_world_size()
    for name, param in policy.named_parameters():
        owner = sizes.index(min(sizes))
        sizes[owner] += param.numel()
        t = param.detach().to(torch.bfloat16).full_tensor()
        if rank == owner:
            weights[name] = t.cpu().contiguous()
            size += t.numel() * 2
            if size >= 2**30:
                flush()
        del t
    if weights:
        flush()
    manifests = [None] * len(sizes)
    dist.all_gather_object(manifests, manifest)
    if rank == 0:
        manifest = {k: v for m in manifests for k, v in m.items()}
        (root / "manifest.json").write_text(json.dumps(manifest))
    dist.barrier()
    return root
