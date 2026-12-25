#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2/3 Hardware Profiler: Wall-Clock Throughput (tok/s) & Peak HBM (MB) across L = 1024 .. 32768.
Generates Paper Table 3 comparing:
  - Mamba-2 Bulk Only
  - DeltaProduct (NeurIPS 2025, n_h = 4)
  - Commutator-Edge-SSM (Ours, C=64 Triton Chunked Scan + Boundary Checkpointing)
"""
from __future__ import annotations
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, CommutatorEdgeSSMBlock
from commutator_ssm.baselines import DeltaBaselineBlock, PDSSMBlock
from commutator_ssm.triton_scan import HAS_TRITON


def profile_block(name: str, block: torch.nn.Module, B: int, L: int, D: int, device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    block = block.to(device=device, dtype=dtype)
    x = torch.randn(B, L, D, device=device, dtype=dtype, requires_grad=True)

    # Warmup
    for _ in range(3):
        y = block(x)
        y.sum().backward()
        block.zero_grad(set_to_none=True)
        x.grad = None

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    iters = 10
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
        "L": L,
        "fwd_bwd_ms": round(dt * 1000.0, 2),
        "tok_per_sec": round(tok_per_s, 0),
        "peak_hbm_mb": round(peak_mb, 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Profiler] Device={device} | HAS_TRITON={HAS_TRITON}")
    cfg_ours = ModelConfig.preset("small_125m")
    cfg_mamba = ModelConfig.preset("small_125m")
    cfg_mamba.use_edge_branch = False

    lengths = [1024, 2048, 4096, 8192] if device.type == "cuda" else [256, 512]
    rows = []
    for L in lengths:
        B = max(1, 8192 // L)
        rows.append(profile_block("Mamba2_Bulk", CommutatorEdgeSSMBlock(cfg_mamba), B, L, cfg_ours.d_model, device))
        rows.append(profile_block("DeltaProduct_nh4", DeltaBaselineBlock(cfg_ours.d_model, cfg_ours.n_heads, 4), B, L, cfg_ours.d_model, device))
        rows.append(profile_block("PD_SSM_NeurIPS25", PDSSMBlock(cfg_ours.d_model, cfg_ours.n_heads), B, L, cfg_ours.d_model, device))
        rows.append(profile_block("Commutator_Edge_Ours", CommutatorEdgeSSMBlock(cfg_ours), B, L, cfg_ours.d_model, device))
        print("  L=", L, rows[-4:], flush=True)

    os.makedirs("results", exist_ok=True)
    with open("results/table3_triton_speed.json", "w", encoding="utf-8") as f:
        json.dump({"has_triton": HAS_TRITON, "rows": rows}, f, indent=2)
    print("Saved results/table3_triton_speed.json")


if __name__ == "__main__":
    main()
