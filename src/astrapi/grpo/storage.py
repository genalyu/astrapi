"""Export sharded training weights for generation and verify durable copies before eviction."""

import hashlib, json, os, shutil
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(source, dest, *, release=False):
    dest.mkdir(parents=True, exist_ok=True)
    checks = {}
    for p in sorted(source.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = str(p.relative_to(source))
        dst = dest / rel
        sha = digest(p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or digest(dst) != sha:
            shutil.copyfile(p, dst)
            if digest(dst) != sha:
                raise IOError(f"Archive verification failed: {rel}")
        checks[rel] = sha
    if not checks:
        raise ValueError("Empty archive")
    marker = dest / "verified.json"
    marker.write_text(json.dumps(checks, sort_keys=True))
    if json.loads(marker.read_text()) != checks:
        raise IOError("Archive manifest mismatch")
    if release:
        for rel, sha in checks.items():
            path = source / rel
            if digest(path) == sha:
                path.unlink()


@torch.no_grad()
def export(policy, version):
    root = Path(os.environ["CLUSTER_DIR"]) / "export" / str(version)
    root.mkdir(parents=True, exist_ok=True)
    weights = {}
    manifest = {}
    size = 0

    def flush():
        nonlocal size
        name = f"part-{len(manifest):04d}.safetensors"
        save_file(weights, root / name)
        manifest[name] = digest(root / name)
        weights.clear()
        size = 0

    for name, param in policy.named_parameters():
        t = param.detach().to(torch.bfloat16).full_tensor()
        if dist.get_rank() == 0:
            weights[name] = t.cpu().contiguous()
            size += t.numel() * 2
            if size >= 2**31:
                flush()
        del t
    if dist.get_rank() == 0:
        if weights:
            flush()
        (root / "manifest.json").write_text(json.dumps(manifest))
    dist.barrier()
    return root
