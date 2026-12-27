#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 / v2 Scale Runner (Table 2 v2):
Head-to-Head `medium_350m_hybrid4` vs. `Mamba-2 (350M)` (and `small_125m`) on Streamed HuggingFace FineWeb-Edu.

Features built for multi-hour 1x-8x GPU cloud runs:
  - Zero-disk streaming from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) with automatic exponential-backoff
    reconnect on transient HTTP/CDN drops and `docs_seen` offset resume across Spot-VM restarts.
  - Pre-cached held-out validation set (first 2,500 FineWeb-Edu docs cached once in CPU RAM = ~4.2 MB)
    for fast, zero-network `--eval-every` validation PPL curves + lockstep DDP `dist.barrier()` sync.
  - Supports `--preset medium_350m_hybrid4` (`6/24` SO(8) edge layers `[3,7,11,15,19,23]`, ~1.22x wall-clock)
    and `--match-mamba2-params` (`353.71M` vs. Mamba-2 `355.52M`, 64-aligned `mlp_hidden=2688`).

Usage:
  # Multi-GPU Node (e.g. 4x H100 / 4x A100 via torchrun DDP):
  torchrun --standalone --nproc_per_node=4 scripts/train_fineweb_scale.py \
    --preset medium_350m_hybrid4 --arch mamba2 --seq-len 2048 --micro-batch 8 --grad-accum 4 --steps 10000 --auto-resume
  torchrun --standalone --nproc_per_node=4 scripts/train_fineweb_scale.py \
    --preset medium_350m_hybrid4 --arch ours --match-mamba2-params --seq-len 2048 --micro-batch 8 --grad-accum 4 --steps 10000 --auto-resume
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, HybridCommutatorLM
from commutator_ssm.baselines import build_mamba2_baseline

VAL_SKIP_DOCS = 2500  # First 2,500 FineWeb-Edu documents reserved strictly for held-out validation PPL!


def _synthetic_fallback_stream(seq_len: int, micro_batch: int, seed: int = 42):
    """Offline smoke-test fallback used ONLY when `--synthetic-smoke` is explicitly passed."""
    rng = np.random.default_rng(seed)
    while True:
        chunk = torch.from_numpy(rng.integers(0, 50257, size=(micro_batch, seq_len + 1), dtype=np.int64))
        yield chunk[:, :-1], chunk[:, 1:], 0


def fineweb_token_stream(
    seq_len: int,
    micro_batch: int,
    rank: int = 0,
    world_size: int = 1,
    is_val: bool = False,
    initial_docs_seen: int = 0,
    synthetic_smoke: bool = False,
):
    """
    Streams real HuggingFace FineWeb-Edu `sample-10BT` tokens with zero multi-TB disk download,
    automatic exponential-backoff reconnect on transient HTTP drops, and `docs_seen` tracking for Spot resume.
    Yields `(x, y, docs_seen_on_this_rank)`.
    """
    if synthetic_smoke:
        yield from _synthetic_fallback_stream(seq_len, micro_batch, seed=(999 if is_val else 42 + rank))
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10_000_000  # suppress harmless >1024 length warning during long-doc BPE encode

    docs_seen = int(initial_docs_seen)
    buf: list[int] = []
    needed = micro_batch * (seq_len + 1)
    retry_attempt = 0

    while True:
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            if is_val:
                ds_iter = ds.take(VAL_SKIP_DOCS)
            else:
                sharded = ds.skip(VAL_SKIP_DOCS).shard(num_shards=world_size, index=rank)
                ds_iter = sharded.skip(docs_seen) if docs_seen > 0 else sharded

            for row in ds_iter:
                retry_attempt = 0
                buf.extend(tok.encode(row["text"]))
                buf.append(tok.eos_token_id)
                if not is_val:
                    docs_seen += 1
                while len(buf) >= needed:
                    chunk = torch.tensor(buf[:needed], dtype=torch.long).view(micro_batch, seq_len + 1)
                    buf = buf[needed:]
                    yield chunk[:, :-1], chunk[:, 1:], docs_seen

            if is_val:
                return
            # If full 10BT shard completes, wrap cleanly to next epoch
            docs_seen = 0
        except Exception as exc:
            retry_attempt += 1
            if retry_attempt > 8:
                raise RuntimeError(f"FineWeb-Edu stream failed after 8 retries on rank {rank}: {exc}") from exc
            wait_s = min(60.0, 2.0 ** retry_attempt)
            print(
                f"[Stream Retry {retry_attempt}/8 | rank={rank}] Transient error ({exc!r}); "
                f"reconnecting at docs_seen={docs_seen} in {wait_s:.1f}s...",
                flush=True,
            )
            time.sleep(wait_s)


def load_cached_val_batches(
    seq_len: int,
    micro_batch: int,
    n_batches: int = 64,
    synthetic_smoke: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-fetches `n_batches` held-out FineWeb-Edu validation batches into CPU RAM (~4.2 MB at L=2048)."""
    val_stream = fineweb_token_stream(
        seq_len=seq_len, micro_batch=micro_batch, is_val=True, synthetic_smoke=synthetic_smoke
    )
    batches = []
    for _ in range(n_batches):
        try:
            xv, yv, _ = next(val_stream)
            batches.append((xv, yv))
        except StopIteration:
            break
    return batches


@torch.no_grad()
def evaluate_heldout_fineweb_ppl(
    model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    total_nll, total_toks = 0.0, 0
    subset = val_batches if max_batches is None else val_batches[:max_batches]
    for xv, yv in subset:
        xv_d = xv.to(device, non_blocking=True)
        yv_d = yv.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, ce_loss = model(xv_d, targets=yv_d)
        n_t = yv_d.numel()
        total_nll += float(ce_loss.item()) * n_t
        total_toks += n_t
    if was_training:
        model.train()
    mean_nll = total_nll / max(1, total_toks)
    return round(math.exp(min(15.0, mean_nll)), 2)


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int = 400) -> float:
    if step <= warmup:
        return peak_lr * step / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preset",
        choices=["killtest_8m", "small_125m", "medium_350m", "medium_350m_hybrid3", "medium_350m_hybrid4"],
        default="medium_350m_hybrid4",
    )
    parser.add_argument("--arch", choices=["ours", "mamba2"], default="ours")
    parser.add_argument(
        "--edge-stride",
        type=int,
        default=0,
        help="0 = use preset default (4 for medium_350m_hybrid4, 3 for hybrid3, 1 otherwise); >=1 overrides stride",
    )
    parser.add_argument(
        "--edge-layers",
        type=str,
        default="",
        help="Optional explicit comma-separated 0-indexed edge layer indices (overrides --edge-stride)",
    )
    parser.add_argument(
        "--match-mamba2-params",
        action="store_true",
        help="Adjust SwiGLU hidden dim (64-aligned) so HybridCommutatorLM params <= matched Mamba-2 baseline",
    )
    parser.add_argument(
        "--grad-checkpoint",
        "--grad-checkpointing",
        dest="grad_checkpoint",
        action="store_true",
        help="Enable per-layer activation checkpointing (fits medium_350m L=2048 on 24GB/40GB GPUs)",
    )
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--val-batches", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=1000, help="Periodic held-out FineWeb-Edu Val PPL interval (0=end only)")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from latest Spot-VM checkpoint")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use deterministic synthetic tokens for fast offline smoke tests")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)

    explicit_layers = (
        tuple(int(x.strip()) for x in args.edge_layers.split(",") if x.strip())
        if args.edge_layers.strip()
        else None
    )
    cfg = ModelConfig.preset(args.preset, vocab_size=50304)  # padded to 64-multiple for Tensor Cores
    if args.edge_stride >= 1:
        cfg.edge_layer_stride = args.edge_stride
    if explicit_layers is not None:
        cfg.edge_layers = explicit_layers
    cfg.phrase_ema_decay = 0.05
    cfg.grad_checkpointing = args.grad_checkpoint

    if args.arch == "mamba2":
        model = build_mamba2_baseline(cfg)
        arch_tag = "mamba2"
    else:
        if args.match_mamba2_params:
            cfg.match_mamba2_params(align=64)
        model = HybridCommutatorLM(cfg)
        if cfg.edge_layers is not None:
            arch_tag = f"ours_e{len(model.edge_layer_indices)}"
        elif cfg.edge_layer_stride > 1:
            arch_tag = f"ours_s{cfg.edge_layer_stride}"
        else:
            arch_tag = "ours"
        if args.match_mamba2_params:
            arch_tag += "_matched"

    base_preset_name = "medium_350m" if args.preset.startswith("medium_350m") else args.preset
    model = model.to(device)
    n_params = model.num_parameters()
    n_edge_layers = model.num_edge_layers()
    gpu_str = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    if rank == 0:
        print(
            f"[Scale Train] arch={arch_tag} | preset={args.preset} (base={base_preset_name}) "
            f"| edge_layers={n_edge_layers}/{cfg.n_layers} {list(model.edge_layer_indices)} "
            f"| mlp_hidden={cfg.mlp_hidden_dim or cfg.default_mlp_hidden_dim()} | params={n_params:,d} "
            f"| grad_ckpt={cfg.grad_checkpointing} | world={world_size} | gpu={gpu_str}",
            flush=True,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    os.makedirs(args.save_dir, exist_ok=True)
    latest_ckpt = os.path.join(args.save_dir, f"{base_preset_name}_{arch_tag}_latest.pt")
    log_path = os.path.join(args.save_dir, f"{base_preset_name}_{arch_tag}_log.json")

    start_step = 1
    prior_wall_sec = 0.0
    initial_docs_seen = 0
    log_rows = []
    if args.auto_resume and os.path.exists(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "opt" in ckpt and ckpt["opt"] is not None:
            opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        prior_wall_sec = float(ckpt.get("wall_sec", 0.0))
        docs_by_rank = ckpt.get("docs_seen_by_rank", {})
        initial_docs_seen = int(docs_by_rank.get(str(rank), ckpt.get("docs_seen_rank0", 0)))
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8-sig") as f:
                log_rows = json.load(f)
        if rank == 0:
            print(
                f"[Auto-Resume] Resumed {latest_ckpt} at step {start_step}/{args.steps} "
                f"(prior_wall={prior_wall_sec:.1f}s, docs_seen_r0={initial_docs_seen})!",
                flush=True,
            )

    val_batches = []
    if rank == 0:
        val_batches = load_cached_val_batches(
            seq_len=args.seq_len,
            micro_batch=args.micro_batch,
            n_batches=args.val_batches,
            synthetic_smoke=args.synthetic_smoke,
        )
        print(f"[Val Cache] Pre-cached {len(val_batches)} held-out validation batches in CPU RAM.", flush=True)
    if ddp:
        dist.barrier()

    if ddp:
        model = DDP(model, device_ids=[device.index])

    raw_m = model.module if ddp else model
    stream = fineweb_token_stream(
        args.seq_len,
        args.micro_batch,
        rank=rank,
        world_size=world_size,
        is_val=False,
        initial_docs_seen=initial_docs_seen,
        synthetic_smoke=args.synthetic_smoke,
    )
    docs_seen_local = initial_docs_seen
    t0 = time.time()

    model.train()
    for step in range(start_step, args.steps + 1):
        lr_now = cosine_lr(step, args.steps, args.lr, warmup=args.warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0

        ramp = max(0.0, min(1.0, (step - 0.15 * args.steps) / max(1.0, 0.20 * args.steps)))
        g_l1 = 0.004 + 0.080 * ramp

        for micro in range(args.grad_accum):
            x, y, docs_seen_local = next(stream)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if ddp:
                model.require_backward_grad_sync = (micro == args.grad_accum - 1)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, ce_loss = model(x, targets=y)
                total_loss = ce_loss
                if getattr(raw_m, "last_gate_activity", None) is not None:
                    total_loss = total_loss + g_l1 * raw_m.last_gate_activity
                scaled_loss = total_loss / args.grad_accum
            scaled_loss.backward()
            ce_accum += float(ce_loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        need_log = (step % 50 == 0) or (step == start_step) or (step == args.steps)
        need_eval = args.eval_every > 0 and (step % args.eval_every == 0) and (step < args.steps)
        need_save = (step % args.save_every == 0) or (step == args.steps)

        if rank == 0 and (need_log or need_eval):
            ppl = math.exp(min(15.0, ce_accum))
            toks = step * args.micro_batch * args.grad_accum * args.seq_len * world_size
            session_elapsed = max(1e-3, time.time() - t0)
            cum_wall = prior_wall_sec + session_elapsed
            toks_since_resume = (step - start_step + 1) * args.micro_batch * args.grad_accum * args.seq_len * world_size
            gate_mean = (
                round(float(raw_m.last_edge_gate_mean.item()), 5)
                if getattr(raw_m, "last_edge_gate_mean", None) is not None
                else 0.0
            )
            row = {
                "step": step,
                "ce_loss": round(ce_accum, 4),
                "train_ppl": round(ppl, 2),
                "gate_mean": gate_mean,
                "tokens": toks,
                "tok_per_sec": round(toks_since_resume / session_elapsed, 1),
                "sec": round(cum_wall, 1),
            }
            if need_eval and val_batches:
                row["val_ppl"] = evaluate_heldout_fineweb_ppl(
                    raw_m, val_batches=val_batches, device=device, max_batches=min(32, len(val_batches))
                )
            log_rows.append(row)
            val_str = f" | val_ppl={row['val_ppl']:.2f}" if "val_ppl" in row else ""
            gate_str = f" | gate={gate_mean:.4f}" if n_edge_layers > 0 else ""
            print(
                f"  step {step:6d}/{args.steps} | ce={ce_accum:.4f} | train_ppl={ppl:.2f}{val_str}{gate_str} "
                f"| toks={toks/1e6:.1f}M ({row['tok_per_sec']:.0f} tok/s) | lr={lr_now:.2e} | wall={cum_wall:.1f}s",
                flush=True,
            )

        if need_save:
            docs_by_rank = {str(rank): docs_seen_local}
            if ddp:
                gathered = [None for _ in range(world_size)]
                dist.all_gather_object(gathered, (rank, docs_seen_local))
                docs_by_rank = {str(r_i): int(d_i) for r_i, d_i in gathered}
            if rank == 0:
                cum_wall = round(prior_wall_sec + (time.time() - t0), 1)
                tmp_ckpt = latest_ckpt + ".tmp"
                torch.save(
                    {
                        "step": step,
                        "preset": args.preset,
                        "arch_tag": arch_tag,
                        "wall_sec": cum_wall,
                        "docs_seen_rank0": docs_seen_local,
                        "docs_seen_by_rank": docs_by_rank,
                        "config": raw_m.cfg.__dict__,
                        "model": raw_m.state_dict(),
                        "opt": opt.state_dict(),
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, latest_ckpt)
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(log_rows, f, indent=2)

        if ddp and (need_eval or need_save):
            dist.barrier()

    if rank == 0:
        session_elapsed = max(1e-3, time.time() - t0)
        wall_sec = round(prior_wall_sec + session_elapsed, 1)
        val_ppl = evaluate_heldout_fineweb_ppl(raw_m, val_batches=val_batches, device=device)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        # Export compact BF16 inference weights (~710 MB for 350M vs 4.26 GB full optimizer ckpt) for fast eval & download
        weights_ckpt = os.path.join(args.save_dir, f"{base_preset_name}_{arch_tag}_weights_bf16.pt")
        bf16_sd = {
            k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in raw_m.state_dict().items()
        }
        torch.save(
            {"step": args.steps, "preset": args.preset, "arch_tag": arch_tag, "config": raw_m.cfg.__dict__, "model": bf16_sd},
            weights_ckpt,
        )
        total_tokens = args.steps * args.micro_batch * args.grad_accum * args.seq_len * world_size
        ran_tokens = max(0, (args.steps - start_step + 1)) * args.micro_batch * args.grad_accum * args.seq_len * world_size
        tok_s = round(ran_tokens / session_elapsed, 1) if ran_tokens > 0 else (log_rows[-1]["tok_per_sec"] if log_rows else 0.0)
        final_report = {
            "preset": base_preset_name,
            "requested_preset": args.preset,
            "arch": args.arch,
            "arch_tag": arch_tag,
            "params": n_params,
            "n_layers": raw_m.cfg.n_layers,
            "num_edge_layers": n_edge_layers,
            "edge_layer_stride": 0 if args.arch == "mamba2" else raw_m.cfg.edge_layer_stride,
            "edge_layer_indices": list(raw_m.edge_layer_indices),
            "mlp_hidden_dim": raw_m.cfg.mlp_hidden_dim or raw_m.cfg.default_mlp_hidden_dim(),
            "grad_checkpointing": raw_m.cfg.grad_checkpointing,
            "gpu_name": gpu_str,
            "world_size": world_size,
            "steps": args.steps,
            "seq_len": args.seq_len,
            "total_tokens": total_tokens,
            "tok_per_sec": tok_s,
            "heldout_fineweb_val_ppl": val_ppl,
            "final_train_ppl": log_rows[-1]["train_ppl"] if log_rows else None,
            "peak_vram_mb": peak_mb,
            "wall_sec": wall_sec,
            "wall_hours": round(wall_sec / 3600.0, 2),
            "checkpoint": latest_ckpt,
            "weights_bf16_checkpoint": weights_ckpt,
        }
        out_json = args.out_json or f"results/table2_v2_{base_preset_name}_{arch_tag}.json"
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2)
        print(f"\n[DONE Table 2 v2 | {base_preset_name} | {arch_tag}] {json.dumps(final_report)}", flush=True)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
