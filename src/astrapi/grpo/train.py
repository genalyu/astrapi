"""Full-parameter on-policy GRPO. One trajectory per FSDP rank."""

import datetime, json, os, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from .collect import episode
from .policy import load, response_logps
from .storage import archive, export
from . import rpc


def initialize():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=6))
    assert dist.get_world_size() == 8
    proc, model = load(os.environ["MODEL"], "cpu")
    model.train().requires_grad_(True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    text = model.model.language_model
    for layer in [*text.layers, model.model.visual, text.embed_tokens, model.lm_head]:
        fully_shard(layer.float(), mp_policy=mp, reshard_after_forward=True)
    for p in model.parameters():
        if p.device.type == "cpu":
            p.data = p.data.float()
    fully_shard(model, mp_policy=mp, reshard_after_forward=True)
    print(
        "sharded",
        rank,
        sum(p.numel() for p in model.parameters()),
        torch.cuda.memory_allocated(),
        flush=True,
    )
    return proc, model


def gather(values):
    row = torch.tensor(values, device="cuda", dtype=torch.float32)
    data = torch.empty((8 * len(values),), device="cuda", dtype=row.dtype)
    dist.all_gather_into_tensor(data, row)
    return data.view(8, -1)


def advantages(r):
    return (r - r.mean()) / r.std(unbiased=False).clamp_min(0.05)


def objective(logp, old, adv):
    ratio = (logp - old).clamp(-20, 20).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum()


def effective_turn(proc, turn):
    # Retain the causal prefix (deltas accumulate), never the unused suffix.
    last = max(turn["executed_rows"])
    if last + 1 == len(turn["anchors"]):
        return turn
    count = 0
    for n, token in enumerate(proc.tokenizer.convert_ids_to_tokens(turn["ids"]), 1):
        count += token.count("]")
        if count > last:
            return {**turn, **{k: turn[k][:n] for k in ("ids", "support", "old")}}
    raise ValueError("Missing executed anchor token boundary")


def update(proc, model, opt, turns, adv, n, first):
    turns = [effective_turn(proc, t) for t in turns]
    # An unguided lane must participate in FSDP, with exactly zero loss.
    pad = [turns[0] if dist.get_rank() == first else None]
    dist.broadcast_object_list(pad, src=first)

    opt.zero_grad(set_to_none=True)
    total = sum(len(t["ids"]) for t in turns)
    loss_sum = 0.0
    for i in range(n):
        # All ranks must run the same number of collectives. Padding has zero loss.
        item = turns[i] if i < len(turns) else pad[0]
        logp = response_logps(proc, model, item, "cuda")
        old = torch.tensor(item["old"], device="cuda")
        loss = objective(logp, old, adv) / total if i < len(turns) else logp.sum() * 0
        loss.backward()
        loss_sum += loss.detach()
        if not dist.get_rank():
            print("backward", i + 1, n, float(loss), flush=True)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    norm = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
    if not norm > 0:
        raise RuntimeError("No gradient on a nonconstant group")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(gather([float(loss_sum)]).mean()), norm


def main():
    import wandb

    rank = int(os.environ["LOCAL_RANK"])
    root = Path(os.environ["RUN_DIR"])
    root.mkdir(exist_ok=True, parents=True)
    cos = Path(os.environ["COS_ROOT"])
    run = None
    if rank == 0:
        run = wandb.init(
            project="astrapi",
            name=root.name,
            id=os.environ["WANDB_RUN_ID"],
            resume="allow",
            dir=str(root),
            mode="online",
            config=dict(
                model="Qwen3.8-27B",
                full_finetune=True,
                group_size=8,
                temperature=0.8,
                top_p=0.95,
                thinking=False,
                gain=0.5,
                lr=1e-6,
                pi="pi05-libero",
            ),
        )
        print("W&B", run.url, flush=True)
    proc, model = initialize()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True, weight_decay=0.0)
    version = 0
    pool = ThreadPoolExecutor(2)
    pending = []
    # Optional bootstrap collector uses the same immutable episode cache.
    if os.getenv("BOOTSTRAP_PID"):
        while Path("/proc/" + os.environ["BOOTSTRAP_PID"]).exists():
            time.sleep(2)
    for group in range(int(os.getenv("GROUPS_TO_RUN", "500"))):
        start = time.time()
        e = episode(root, group, version, rank)
        stats = gather(
            [
                e["reward"],
                e["success"],
                e["steps"],
                len(e["turns"]),
                e["guided"],
                e["hits"],
                e["accepted"],
                len(e["requests"]),
                sum(q["status"] == "terminal_unused" for q in e["requests"]),
                e["control_s"],
            ]
        )
        adv = advantages(stats[:, 0])
        metrics = dict(
            group=group,
            task=e["task"],
            index=e["index"],
            success=float(stats[:, 1].mean()),
            reward=float(stats[:, 0].mean()),
            steps=float(stats[:, 2].mean()),
            turns=float(stats[:, 3].mean()),
            guided_fraction=float(stats[:, 4].sum() / stats[:, 2].sum()),
            anchor_hit_rate=float(stats[:, 5].sum() / stats[:, 6].sum().clamp_min(1)),
            reward_std=float(stats[:, 0].std(unbiased=False)),
            rollout_s=time.time() - start,
            version=version,
            control=e["control"],
            decisions=float((stats[:, 3] > 0).sum()),
            requests=float(stats[:, 7].sum()),
            terminal_unused=float(stats[:, 8].sum()),
            control_seconds=float(stats[:, 9].mean()),
        )
        if rank == 0:
            print("group", metrics, flush=True)
            run.log(metrics)
        eligible = (stats[:, 3] > 0) & (adv != 0)
        if eligible.any().item():
            first = int(eligible.nonzero()[0].item())
            loss, norm = update(
                proc, model, opt, e["turns"], adv[rank], int(stats[:, 3].max()), first
            )
            version += 1
            if rank == 0:
                print("optimizer step", version, loss, norm, flush=True)
                run.log(dict(update=version, loss=loss, grad_norm=norm))
            path = export(model, version)
            if (
                rpc.call(os.environ["ROLLOUT_HOST"], 24700 + rank, step=version)
                != version
            ):
                raise RuntimeError("Rollout version mismatch")
            dist.barrier()
            if rank == 0:
                print("synced", version, flush=True)
                run.log(dict(rollout_version=version))
                pending.append(
                    pool.submit(
                        archive, path, cos / "weights" / str(version), release=True
                    )
                )
        if rank == 0:
            log = root / f'group-{group}-v{e["step"]}'
            (log / "metrics.json").write_text(json.dumps(metrics))
            pending.append(
                pool.submit(archive, log, cos / "episodes" / log.name, release=True)
            )
            while pending and (len(pending) > 4 or pending[0].done()):
                pending.pop(0).result()
        dist.barrier()
    for f in pending:
        f.result()
    pool.shutdown()
    if run:
        run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
