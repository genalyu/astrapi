"""Full-parameter on-policy GRPO. Balance decisions across ranks after normalizing each group."""

import datetime, json, os, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from .collect import episode
from .policy import load, response_logps
from .storage import archive, export, persist, release_snapshot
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


def schedule(proc, batches):
    jobs = []
    for episodes, adv in batches:
        for e, a in zip(episodes, adv.tolist(), strict=True):
            if not a:
                continue
            turns = [effective_turn(proc, t) for t in e["turns"]]
            total = sum(len(t["ids"]) for t in turns)
            for t in turns:
                jobs.append((t, a, total * len(batches)))
    # Adjacent lengths share a collective. FSDP averages over eight ranks.
    return sorted(jobs, key=lambda x: len(x[0]["ids"]), reverse=True)


def update(proc, model, opt, jobs):
    opt.zero_grad(set_to_none=True)
    loss_sum = 0.0
    n = (len(jobs) + 7) // 8
    for i in range(n):
        j = i * 8 + dist.get_rank()
        item, adv, total = jobs[j] if j < len(jobs) else jobs[-1]
        logp = response_logps(proc, model, item, "cuda")
        old = torch.tensor(item["old"], device="cuda")
        loss = objective(logp, old, adv) / total if j < len(jobs) else logp.sum() * 0
        loss.backward()
        loss_sum += loss.detach()
        if not dist.get_rank():
            print("backward", i + 1, n, float(loss.detach()), flush=True)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    norm = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
    if not norm > 0:
        raise RuntimeError("No gradient on a nonconstant group")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(gather([float(loss_sum)]).mean()), norm


@torch.no_grad()
def reconcile(model, root):
    """After optimizer replay preserve FP32 residuals only where BF16 agrees."""
    from safetensors import safe_open

    params = dict(model.named_parameters())
    rank = dist.get_rank()
    count = torch.zeros((), device="cuda", dtype=torch.long)
    for name in sorted(json.loads((root / "manifest.json").read_text())):
        with safe_open(root / name, framework="pt") as st:
            for k in st.keys():
                p = params.pop(k)
                assert p.placements[0].dim == 0
                v = p.to_local()
                n = (p.shape[0] + 7) // 8
                saved = st.get_slice(k)[rank * n : rank * n + len(v)].to(v.device)
                bad = v.bfloat16() != saved
                count += bad.sum()
                v.copy_(torch.where(bad, saved.float(), v))
                if not torch.equal(v.bfloat16(), saved):
                    raise ValueError(k)
    if params:
        raise ValueError("incomplete recovery")
    dist.all_reduce(count)
    if not rank:
        print("verified BF16; restored", count.item(), flush=True)


def main(state=None, version=0, start_group=0):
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
    if state is None:
        proc, model = initialize()
        opt = torch.optim.AdamW(
            model.parameters(), lr=1e-6, fused=True, weight_decay=0.0
        )
    else:
        proc, model, opt = state
        os.environ["ROLLOUT_HOST"] = os.environ["SIM_HOST"]
        reconcile(model, Path(os.environ["CLUSTER_DIR"]) / "export" / str(version))
    width = int(os.getenv("ENV_COUNT", "16"))
    assert width in (8, 16, 24, 32)
    interval = int(os.getenv("SAVE_EVERY", "50"))
    if interval < 1:
        raise ValueError("SAVE_EVERY must be positive")
    end = int(os.getenv("GROUPS_TO_RUN", "500"))
    assert width % int(os.getenv("ROLLOUT_REPLICAS", "4")) == 0
    collectors = ThreadPoolExecutor(width // 8)
    pool = ThreadPoolExecutor(2)
    pending = []
    snapshots = ThreadPoolExecutor(1)
    saves = []
    latest = None
    # Optional bootstrap collector uses the same immutable episode cache.
    if os.getenv("BOOTSTRAP_PID"):
        while Path("/proc/" + os.environ["BOOTSTRAP_PID"]).exists():
            time.sleep(2)
    minimum = int(os.getenv("MIN_DECISIONS", "32"))
    assert minimum >= 1
    window = []
    collected = 0
    window_start = time.time()
    for base in range(start_group, end, width // 8):
        start = time.time()
        groups = range(base, min(end, base + width // 8))
        futures = [
            collectors.submit(episode, root, g, version, rank, i)
            for i, g in enumerate(groups)
        ]
        local = [f.result() for f in futures]
        dist.barrier()
        batches = []
        logs = []
        for group, e in zip(groups, local, strict=True):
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
                anchor_hit_rate=float(
                    stats[:, 5].sum() / stats[:, 6].sum().clamp_min(1)
                ),
                reward_std=float(stats[:, 0].std(unbiased=False)),
                rollout_s=time.time() - start,
                version=version,
                control=e["control"],
                decisions=float((stats[:, 3] > 0).sum()),
                requests=float(stats[:, 7].sum()),
                terminal_unused=float(stats[:, 8].sum()),
                control_seconds=float(stats[:, 9].mean()),
            )
            log = root / f"group-{group}-v{version}"
            logs.append((log, metrics))
            episodes = [json.loads((log / f"{r}.json").read_text()) for r in range(8)]
            replies = [q for ep in episodes for q in ep["requests"] if "latency_s" in q]
            segments = [s for ep in episodes for s in ep["segments"]]
            metrics.update(
                env_count=len(groups) * 8,
                sim_hz=sum(ep["steps"] for ep in episodes)
                / sum(ep["control_s"] for ep in episodes),
                stale_fraction=sum(
                    q["status"] in ("expired_close", "stale_open", "stale_motion")
                    for q in replies
                )
                / max(1, len(replies)),
                latency_s=sum(q["latency_s"] for q in replies) / max(1, len(replies)),
                **{
                    k: sum(seg.get(k, 0) for seg in segments) / max(1, len(segments))
                    for k in ("render_s", "pi_s", "retry_s", "retries", "skipped")
                },
            )
            if rank == 0:
                print("group", metrics, flush=True)
                run.log(metrics)
            batches.append((episodes, adv))
        # All samples in the window use the identical policy version.
        for episodes, adv in batches:
            assert all(e["step"] == version for e in episodes)
            collected += sum(
                len(e["turns"])
                for e, a in zip(episodes, adv.tolist(), strict=True)
                if a
            )
            window.append((episodes, adv))
        if not rank:
            print("accumulated", version, collected, len(window), flush=True)
            run.log(
                dict(
                    accumulated_decisions=collected,
                    window_groups=len(window),
                    minimum_decisions=minimum,
                )
            )
        if collected >= minimum:
            jobs = schedule(proc, window)
            assert len(jobs) == collected
            window = []
            collected = 0
            t = time.monotonic()
            loss, norm = update(proc, model, opt, jobs)
            elapsed = time.monotonic() - t
            version += 1
            if rank == 0:
                print("optimizer step", version, loss, norm, flush=True)
                run.log(
                    dict(
                        effective_turns=len(jobs),
                        padding=(-len(jobs)) % 8,
                        train_s=elapsed,
                        update=version,
                        loss=loss,
                        grad_norm=norm,
                    )
                )
            t = time.monotonic()
            if rank == 0 and latest is not None:
                release_snapshot(latest)
                latest = None
            path = export(model, version)
            if rank == 0:
                if version % interval == 0:
                    saves.append(snapshots.submit(persist, path, cos))
                else:
                    latest = path
            exported = time.monotonic() - t
            # One version fence per replica, including any terminal decode.
            replicas = int(os.getenv("ROLLOUT_REPLICAS", "4"))
            if rank < replicas:
                for attempt in range(180):
                    try:
                        ready = rpc.call(
                            os.environ["ROLLOUT_HOST"], 24700 + rank, step=version
                        )
                    except RuntimeError as exc:
                        if str(exc) != "version mismatch" or attempt == 179:
                            raise
                        time.sleep(1)
                        continue
                    if ready != version:
                        raise RuntimeError("Rollout version mismatch")
                    break
            dist.barrier()
            if rank == 0:
                print("synced", version, flush=True)
                timing = dict(
                    export_s=exported,
                    sync_s=time.monotonic() - t - exported,
                    cycle_s=time.time() - window_start,
                    effective=len(jobs),
                    train_s=elapsed,
                )
                print("timing", timing, flush=True)
                run.log(dict(rollout_version=version, **timing))
                if version % interval == 0:
                    # Keep the transport snapshot until both readers finish.
                    saves.append(snapshots.submit(release_snapshot, path, saves[-1]))
                while saves and (saves[0].done() or len(saves) > 4):
                    saves.pop(0).result()
            window_start = time.time()
        if rank == 0:
            for log, metrics in logs:
                (log / "metrics.json").write_text(json.dumps(metrics))
                pending.append(
                    pool.submit(archive, log, cos / "episodes" / log.name, release=True)
                )
            while pending and (len(pending) > 4 or pending[0].done()):
                pending.pop(0).result()
        dist.barrier()
    if not rank and collected:
        print("unapplied final decisions", collected, flush=True)
    if rank == 0 and latest is not None:
        persist(latest, cos)
        release_snapshot(latest)
    for f in saves:
        f.result()
    snapshots.shutdown()
    for f in pending:
        f.result()
    pool.shutdown()
    if run:
        run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
