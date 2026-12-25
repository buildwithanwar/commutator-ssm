#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 Scale Runner (Table 2): 125M (1x L4/RTX 5070/A100) & 350M (1x-4x L4/A100/H100 via torchrun DDP)
Zero-Disk HuggingFace FineWeb-Edu Streaming Pretraining with Spot-VM Auto-Resume & Held-Out Val PPL.

Usage:
  # Single GPU (e.g. 1x NVIDIA L4 24GB on GCP $300 credit, or 1x A100):
  python scripts/train_fineweb_scale.py --preset small_125m --arch mamba2 --steps 5000 --auto-resume
  python scripts/train_fineweb_scale.py --preset small_125m --arch ours   --steps 5000 --auto-resume

  # Multi-GPU Node (e.g. 4x L4 or 4x A100/H100 via torchrun DDP):
  torchrun --standalone --nproc_per_node=4 scripts/train_fineweb_scale.py \
    --preset medium_350m --arch ours --seq-len 2048 --micro-batch 4 --grad-accum 8 --steps 10000 --auto-resume
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, HybridCommutatorLM
from commutator_ssm.baselines import build_mamba2_baseline

VAL_SKIP_DOCS = 2500  # First 2,500 FineWeb-Edu documents reserved strictly for held-out validation PPL!


def fineweb_token_stream(
    seq_len: int,
    micro_batch: int,
    rank: int = 0,
    world_size: int = 1,
    is_val: bool = False,
):
    """Streams real HuggingFace FineWeb-Edu sample-10BT tokens with zero multi-TB disk download!"""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    if is_val:
        ds = ds.take(VAL_SKIP_DOCS)
    else:
        ds = ds.skip(VAL_SKIP_DOCS).shard(num_shards=world_size, index=rank)

    buf = []
    needed = micro_batch * (seq_len + 1)
    for row in ds:
        buf.extend(tok.encode(row["text"]))
        buf.append(tok.eos_token_id)
        while len(buf) >= needed:
            chunk = torch.tensor(buf[:needed], dtype=torch.long).view(micro_batch, seq_len + 1)
            buf = buf[needed:]
            yield chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate_heldout_fineweb_ppl(model, seq_len: int, micro_batch: int, device: torch.device, n_batches: int = 64) -> float:
    model.eval()
    val_stream = fineweb_token_stream(seq_len=seq_len, micro_batch=micro_batch, is_val=True)
    total_nll, total_toks = 0.0, 0
    for _ in range(n_batches):
        try:
            xv, yv = next(val_stream)
        except StopIteration:
            break
        xv, yv = xv.to(device, non_blocking=True), yv.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, ce_loss = model(xv, targets=yv)
        n_t = yv.numel()
        total_nll += float(ce_loss.item()) * n_t
        total_toks += n_t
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
    parser.add_argument("--preset", choices=["small_125m", "medium_350m"], default="small_125m")
    parser.add_argument("--arch", choices=["ours", "mamba2"], default="ours")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from latest Spot-VM checkpoint")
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

    cfg = ModelConfig.preset(args.preset, vocab_size=50304)  # padded to 64-multiple for Tensor Cores
    cfg.phrase_ema_decay = 0.05
    model = HybridCommutatorLM(cfg) if args.arch == "ours" else build_mamba2_baseline(cfg)
    model = model.to(device)
    n_params = model.num_parameters()
    if rank == 0:
        gpu_str = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        print(f"[Scale Train] arch={args.arch} | preset={args.preset} | params={n_params:,d} | world={world_size} | gpu={gpu_str}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    os.makedirs(args.save_dir, exist_ok=True)
    latest_ckpt = os.path.join(args.save_dir, f"{args.preset}_{args.arch}_latest.pt")
    log_path = os.path.join(args.save_dir, f"{args.preset}_{args.arch}_log.json")

    start_step = 1
    log_rows = []
    if args.auto_resume and os.path.exists(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as f:
                log_rows = json.load(f)
        if rank == 0:
            print(f"[Auto-Resume] Resumed {latest_ckpt} cleanly at step {start_step}/{args.steps}!", flush=True)

    if ddp:
        model = DDP(model, device_ids=[device.index])

    raw_m = model.module if ddp else model
    stream = fineweb_token_stream(args.seq_len, args.micro_batch, rank=rank, world_size=world_size, is_val=False)
    t0 = time.time()

    model.train()
    for step in range(start_step, args.steps + 1):
        lr_now = cosine_lr(step, args.steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0

        ramp = max(0.0, min(1.0, (step - 0.15 * args.steps) / max(1.0, 0.20 * args.steps)))
        g_l1 = 0.004 + 0.080 * ramp

        for micro in range(args.grad_accum):
            x, y = next(stream)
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

        if rank == 0 and (step % 50 == 0 or step == start_step):
            ppl = math.exp(min(15.0, ce_accum))
            toks = step * args.micro_batch * args.grad_accum * args.seq_len * world_size
            row = {
                "step": step,
                "ce_loss": round(ce_accum, 4),
                "train_ppl": round(ppl, 2),
                "tokens": toks,
                "sec": round(time.time() - t0, 1),
            }
            log_rows.append(row)
            print(
                f"  step {step:6d}/{args.steps} | ce={ce_accum:.4f} | train_ppl={ppl:.2f} "
                f"| toks={toks/1e6:.1f}M | lr={lr_now:.2e} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            torch.save({"step": step, "config": cfg.__dict__, "model": raw_m.state_dict(), "opt": opt.state_dict()}, latest_ckpt)
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log_rows, f, indent=2)

    if rank == 0:
        val_ppl = evaluate_heldout_fineweb_ppl(raw_m, seq_len=args.seq_len, micro_batch=args.micro_batch, device=device)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        final_report = {
            "preset": args.preset,
            "arch": args.arch,
            "params": n_params,
            "steps": args.steps,
            "seq_len": args.seq_len,
            "total_tokens": args.steps * args.micro_batch * args.grad_accum * args.seq_len * world_size,
            "heldout_fineweb_val_ppl": val_ppl,
            "final_train_ppl": log_rows[-1]["train_ppl"] if log_rows else None,
            "peak_vram_mb": peak_mb,
            "wall_sec": round(time.time() - t0, 1),
        }
        out_json = args.out_json or f"results/table2_{args.preset}_{args.arch}.json"
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2)
        print(f"\n[DONE Table 2 | {args.preset} | {args.arch}] {json.dumps(final_report)}", flush=True)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
