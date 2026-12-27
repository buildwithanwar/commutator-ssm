#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2/3 Hardware Profiler (v1 & v2 A100/H100 Ready):
Wall-Clock Throughput (tok/s), End-to-End Hybrid-LM Speedup Ratios, & Peak HBM (MB) across L = 1024 .. 32768.

Generates Paper Table 3 comparing:
  1. Single-Block SRAM @triton.jit Throughput & Peak HBM:
     - Mamba-2 Bulk Only
     - DeltaProduct (NeurIPS 2025, n_h = 4)
     - PD-SSM (NeurIPS 2025, IBM)
     - Commutator-Edge-SSM (Ours, C=64 Triton Chunked Scan + Boundary Checkpointing)
  2. Optional (--include-full-lm) Full 12L/24L LM Throughput & Wall-Clock Ratio vs. Mamba-2:
     - Compares Mamba-2 vs. Full-Edge (stride=1) vs. Hybrid-Edge (stride=2, 3, 4 & param-matched).

Examples:
  # Default v1 reproduction (d=768, L=1024..8192 -> results/table3_triton_speed.json):
  python scripts/benchmark_triton_speed.py

  # v2 A100 / H100 80GB Full Table 3 (d=768 & d=1024 up to L=32768 + 24L 350M Hybrid-Edge end-to-end table):
  python scripts/benchmark_triton_speed.py \
    --preset medium_350m --lengths 1024,2048,4096,8192,16384,32768 \
    --tokens-per-batch 16384 --include-full-lm --iters 20 \
    --out results/table3_v2_a100_h100_speed.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, CommutatorEdgeSSMBlock, HybridCommutatorLM
from commutator_ssm.baselines import DeltaBaselineBlock, PDSSMBlock, build_mamba2_baseline
from commutator_ssm.triton_scan import HAS_TRITON


def get_hardware_metadata(device: torch.device) -> dict:
    meta = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "has_triton": HAS_TRITON,
    }
    if HAS_TRITON:
        import triton
        meta["triton_version"] = triton.__version__
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        meta.update({
            "gpu_name": props.name,
            "sm_count": props.multi_processor_count,
            "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })
    return meta


def profile_block(name: str, block: torch.nn.Module, B: int, L: int, D: int, device: torch.device, iters: int = 10):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    block = block.to(device=device, dtype=dtype)
    x = torch.randn(B, L, D, device=device, dtype=dtype, requires_grad=True)

    for _ in range(3):
        y = block(x)
        y.sum().backward()
        block.zero_grad(set_to_none=True)
        x.grad = None

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        y = block(x)
        y.sum().backward()
        block.zero_grad(set_to_none=True)
        x.grad = None
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    tok_per_s = (B * L) / dt
    del block, x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model": name,
        "B": B,
        "L": L,
        "d_model": D,
        "fwd_bwd_ms": round(dt * 1000.0, 2),
        "tok_per_sec": round(tok_per_s, 0),
        "peak_hbm_mb": round(peak_mb, 1),
    }


def profile_full_lm_hybrid_strides(
    preset: str,
    seq_len: int,
    micro_batch: int,
    grad_checkpointing: bool,
    device: torch.device,
    iters: int = 10,
) -> list[dict]:
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    vocab_size = 50304
    variants = [
        ("Mamba2_Bulk_Only", "mamba2", 1, False),
        ("Commutator_Edge_Full_s1", "ours", 1, False),
        ("Commutator_Edge_Hybrid_s2", "ours", 2, False),
        ("Commutator_Edge_Hybrid_s3", "ours", 3, False),
        ("Commutator_Edge_Hybrid_s4", "ours", 4, False),
        ("Commutator_Edge_Hybrid_s4_ParamMatched", "ours", 4, True),
    ]
    rows = []
    mamba_ms = None
    mamba_params = None

    for label, arch, stride, match_p in variants:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        cfg = ModelConfig.preset(preset, vocab_size=vocab_size, edge_layer_stride=stride)
        cfg.phrase_ema_decay = 0.05
        cfg.grad_checkpointing = grad_checkpointing
        if arch == "mamba2":
            model = build_mamba2_baseline(cfg)
        else:
            if match_p:
                cfg.match_mamba2_params(align=64)
            model = HybridCommutatorLM(cfg)
        model = model.to(device).train()

        inp = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
        tgt = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)

        for _ in range(3):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(inp, targets=tgt)
                if model.last_gate_activity is not None:
                    loss = loss + 0.05 * model.last_gate_activity
            loss.backward()

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(inp, targets=tgt)
                if model.last_gate_activity is not None:
                    loss = loss + 0.05 * model.last_gate_activity
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()

        step_ms = ((time.perf_counter() - t0) / iters) * 1000.0
        tok_s = (micro_batch * seq_len) / (step_ms / 1000.0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        n_params = model.num_parameters()
        n_edge = model.num_edge_layers()

        if arch == "mamba2":
            mamba_ms = step_ms
            mamba_params = n_params

        row = {
            "model": label,
            "preset": preset,
            "n_layers": cfg.n_layers,
            "num_edge_layers": n_edge,
            "edge_layer_stride": 0 if arch == "mamba2" else stride,
            "params": n_params,
            "param_delta_pct_vs_mamba2": round(100.0 * (n_params - mamba_params) / mamba_params, 2) if mamba_params else 0.0,
            "B": micro_batch,
            "L": seq_len,
            "grad_checkpointing": grad_checkpointing,
            "fwd_bwd_ms": round(step_ms, 2),
            "wall_ratio_vs_mamba2": round(step_ms / mamba_ms, 3) if mamba_ms else 1.0,
            "tok_per_sec": round(tok_s, 0),
            "peak_hbm_mb": round(peak_mb, 1),
        }
        rows.append(row)
        print(
            f"  [Full-LM {preset}] {label:38s} | edge={n_edge:2d}/{cfg.n_layers} | {n_params/1e6:6.2f}M "
            f"({row['param_delta_pct_vs_mamba2']:+.2f}%) | {step_ms:6.1f} ms ({row['wall_ratio_vs_mamba2']:.2f}x) "
            f"| {tok_s:7.0f} tok/s | HBM={peak_mb:.0f} MB",
            flush=True,
        )
        del model, inp, tgt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["small_125m", "medium_350m"], default="small_125m")
    parser.add_argument("--lengths", type=str, default="1024,2048,4096,8192")
    parser.add_argument("--tokens-per-batch", type=int, default=8192)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--include-full-lm", action="store_true", help="Also benchmark full 12L/24L Hybrid-Edge LM ratios")
    parser.add_argument("--full-lm-seq-len", type=int, default=2048)
    parser.add_argument("--full-lm-batch", type=int, default=2)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--out", type=str, default="results/table3_triton_speed.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_metadata(device)
    print(f"[Profiler] Hardware={json.dumps(hw)}", flush=True)

    cfg_ours = ModelConfig.preset(args.preset)
    cfg_mamba = ModelConfig.preset(args.preset)
    cfg_mamba.use_edge_branch = False

    if device.type == "cuda":
        lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    else:
        lengths = [256, 512]

    rows = []
    for L in lengths:
        B = max(1, args.tokens_per_batch // L)
        rows.append(profile_block("Mamba2_Bulk", CommutatorEdgeSSMBlock(cfg_mamba), B, L, cfg_ours.d_model, device, iters=args.iters))
        rows.append(profile_block("DeltaProduct_nh4", DeltaBaselineBlock(cfg_ours.d_model, cfg_ours.n_heads, 4), B, L, cfg_ours.d_model, device, iters=args.iters))
        rows.append(profile_block("PD_SSM_NeurIPS25", PDSSMBlock(cfg_ours.d_model, cfg_ours.n_heads), B, L, cfg_ours.d_model, device, iters=args.iters))
        rows.append(profile_block("Commutator_Edge_Ours", CommutatorEdgeSSMBlock(cfg_ours), B, L, cfg_ours.d_model, device, iters=args.iters))
        print(f"  L={L:5d} (B={B:2d}):", rows[-4:], flush=True)

    payload = {
        "has_triton": HAS_TRITON,
        "hardware": hw,
        "block_preset": args.preset,
        "rows": rows,
    }

    if args.include_full_lm:
        print(f"\n[Full-LM Hybrid-Edge Benchmark | preset={args.preset} | B={args.full_lm_batch}, L={args.full_lm_seq_len}]", flush=True)
        payload["full_lm_hybrid_rows"] = profile_full_lm_hybrid_strides(
            preset=args.preset,
            seq_len=args.full_lm_seq_len,
            micro_batch=args.full_lm_batch,
            grad_checkpointing=args.grad_checkpoint,
            device=device,
            iters=args.iters,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
