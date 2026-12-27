#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2 Hybrid-Edge Layer-Stride Verification & Small-Scale Ablation on Local RTX 5070 (BF16 + Triton 3.6).

Runs two complementary measurements and saves `results/hybrid_edge_stride_ablation.json`:
  1. 24-Layer `medium_350m` (d=1024, L=2048, BF16) End-to-End Fwd+Bwd Throughput & Wall-Clock Ratio:
     Directly measures parameter counts, tok/s, peak VRAM, and wall-clock overhead vs. Mamba-2 across
     stride in {1 (24/24), 2 (12/24), 3 (8/24), 4 (6/24), 4+param_matched, Mamba-2 (0/24)}.
  2. Trained 12-Layer (LCM(1,2,3,4)=12, d=256) Real WikiText-2 + Zero-Shot S_5 OOD (1x..16x) Ablation:
     Trains matched models head-to-head on real Salesforce/WikiText-2 + S_5 swaps + false-alarm prefixes
     comparing Full-Edge (12/12) vs. Hybrid-Edge every 2 (6/12), 3 (4/12), and 4 (3/12) layers vs. Mamba-2 (0/12).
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from commutator_ssm.pytorch_module import ModelConfig, HybridCommutatorLM
from commutator_ssm.baselines import build_mamba2_baseline
from commutator_ssm.tasks import InterleavedS5LanguageDataset
from commutator_ssm.triton_scan import HAS_TRITON
from run_48h_kill_test import compute_dual_objective_loss, evaluate_model


def profile_350m_wallclock_ratios(
    device: torch.device,
    seq_len: int = 1024,
    micro_batch: int = 1,
    grad_checkpointing: bool = False,
    iters: int = 10,
) -> list[dict]:
    """Benchmarks actual 24-layer medium_350m fwd+bwd step time across Full-Edge, Hybrid-Edge, and Mamba-2."""
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    vocab_size = 50304

    specs = [
        ("mamba2_0_of_24", "mamba2", 1, False),
        ("full_edge_24_of_24_s1", "ours", 1, False),
        ("hybrid_edge_12_of_24_s2", "ours", 2, False),
        ("hybrid_edge_8_of_24_s3", "ours", 3, False),
        ("hybrid_edge_6_of_24_s4", "ours", 4, False),
        ("hybrid_edge_6_of_24_s4_matched", "ours", 4, True),
    ]

    rows = []
    mamba_ms = None
    mamba_params = None

    for tag, arch, stride, match_params in specs:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        cfg = ModelConfig.preset("medium_350m", vocab_size=vocab_size, edge_layer_stride=stride)
        cfg.phrase_ema_decay = 0.05
        cfg.grad_checkpointing = grad_checkpointing
        if arch == "mamba2":
            model = build_mamba2_baseline(cfg)
        else:
            if match_params:
                cfg.match_mamba2_params(align=64)
            model = HybridCommutatorLM(cfg)

        model = model.to(device)
        model.train()
        n_params = model.num_parameters()
        n_edge = model.num_edge_layers()
        edge_idx = list(model.edge_layer_indices)

        inp = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
        tgt = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)

        # Warmup Triton + cuBLAS kernels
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

        if arch == "mamba2":
            mamba_ms = step_ms
            mamba_params = n_params

        row = {
            "variant": tag,
            "n_edge_layers": n_edge,
            "n_layers": cfg.n_layers,
            "edge_layer_stride": 0 if arch == "mamba2" else stride,
            "edge_layers": edge_idx,
            "mlp_hidden_dim": cfg.mlp_hidden_dim or cfg.default_mlp_hidden_dim(),
            "params": n_params,
            "param_delta_pct_vs_mamba2": round(100.0 * (n_params - mamba_params) / mamba_params, 2) if mamba_params else 0.0,
            "step_ms": round(step_ms, 2),
            "wall_ratio_vs_mamba2": round(step_ms / mamba_ms, 3) if mamba_ms else 1.0,
            "tok_per_sec": round(tok_s, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        rows.append(row)
        print(
            f"  [350M Profile] {tag:30s} | edge={n_edge:2d}/24 | params={n_params/1e6:6.2f}M "
            f"({row['param_delta_pct_vs_mamba2']:+.2f}%) | {step_ms:6.1f} ms ({row['wall_ratio_vs_mamba2']:.2f}x Mamba-2) "
            f"| {tok_s:7.0f} tok/s | VRAM={peak_mb:.0f} MB",
            flush=True,
        )
        del model, inp, tgt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def build_stride_ablation_model(
    variant_key: str,
    vocab_size: int,
    n_layers: int = 12,
    d_model: int = 256,
    n_heads: int = 4,
    n_edge_slots: int = 4,
) -> HybridCommutatorLM:
    base_cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_edge_slots=n_edge_slots,
        phrase_ema_decay=0.05,
    )
    if variant_key == "mamba2_bulk_only":
        return build_mamba2_baseline(base_cfg)
    if variant_key == "full_edge_stride1":
        base_cfg.edge_layer_stride = 1
        return HybridCommutatorLM(base_cfg)
    if variant_key == "hybrid_edge_stride2":
        base_cfg.edge_layer_stride = 2
        return HybridCommutatorLM(base_cfg)
    if variant_key == "hybrid_edge_stride3":
        base_cfg.edge_layer_stride = 3
        return HybridCommutatorLM(base_cfg)
    if variant_key == "hybrid_edge_stride4":
        base_cfg.edge_layer_stride = 4
        return HybridCommutatorLM(base_cfg)
    raise ValueError(f"Unknown variant_key: {variant_key}")


def train_and_eval_stride_variant(
    variant_key: str,
    seed: int,
    dataset: InterleavedS5LanguageDataset,
    val_dataset: InterleavedS5LanguageDataset,
    n_layers: int,
    d_model: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = build_stride_ablation_model(
        variant_key,
        vocab_size=dataset.total_vocab_size,
        n_layers=n_layers,
        d_model=d_model,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.005, betas=(0.9, 0.95))
    warmup_steps = min(150, max(10, steps // 10))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    gpu_compute_sec = 0.0
    print(
        f"\n=== [{variant_key} | {model.num_edge_layers()}/{n_layers} edge layers {list(model.edge_layer_indices)} "
        f"| {model.num_parameters():,d} params | seed={seed}] ===",
        flush=True,
    )

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_cur = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_cur = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        if step <= int(0.12 * steps):
            sp, fap = 0.006, 0.005
        elif step <= int(0.28 * steps):
            sp, fap = 0.018, 0.012
        else:
            sp, fap = 0.040, 0.020

        batch = dataset.sample_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            rng=rng,
            swap_prob=sp,
            false_alarm_prob=fap,
            min_query_gap=16,
            max_query_gap=48,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        inp = torch.from_numpy(batch["input_ids"]).to(device, non_blocking=True)
        lm_t = torch.from_numpy(batch["lm_targets"]).to(device, non_blocking=True)
        st_t = torch.from_numpy(batch["state_targets"]).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(inp)
            loss, lm_l, st_l = compute_dual_objective_loss(logits, lm_t, st_t, state_weight=3.0)
            if getattr(model, "last_gate_activity", None) is not None:
                ramp = max(0.0, min(1.0, (step - 0.30 * steps) / max(1.0, 0.20 * steps)))
                g_l1 = 0.004 + 0.116 * ramp
                loss = loss + g_l1 * model.last_gate_activity
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_compute_sec += time.perf_counter() - tg0

        if step % max(1, steps // 5) == 0 or step == 1:
            g_mean = float(model.last_edge_gate_mean.item()) if model.last_edge_gate_mean is not None else 0.0
            print(
                f"  step {step:5d}/{steps} | total={loss.item():.4f} "
                f"(lm={lm_l:.3f}, s5={st_l:.3f}, gate={g_mean:.4f}) | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    train_sec = round(time.time() - t0, 1)
    metrics = evaluate_model(model, val_dataset, device, amp_dtype)
    metrics["n_layers"] = n_layers
    metrics["n_edge_layers"] = model.num_edge_layers()
    metrics["edge_layers"] = list(model.edge_layer_indices)
    metrics["params"] = model.num_parameters()
    metrics["train_sec"] = train_sec
    metrics["gpu_compute_sec"] = round(gpu_compute_sec, 1)
    metrics["gpu_step_ms"] = round((gpu_compute_sec / max(1, steps)) * 1000.0, 2)
    if device.type == "cuda":
        metrics["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    print(f"  [DONE {variant_key}] {metrics}", flush=True)

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-layers", type=int, default=4, help="4 matches Table 1/4 protocol (20.5M tok); 12/24 for deeper runs")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-350m-profile", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--out", type=str, default="results/hybrid_edge_stride_ablation.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Hybrid-Edge Ablation] Device={device} | GPU={gpu_name} | AMP={amp_dtype} | TRITON={HAS_TRITON}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8-sig") as f:
            report = json.load(f)
    else:
        report = {
            "gpu_name": gpu_name,
            "amp_dtype": str(amp_dtype),
            "has_triton": HAS_TRITON,
            "n_layers": args.n_layers,
            "d_model": args.d_model,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len_train": args.seq_len,
            "lr": args.lr,
            "seed": args.seed,
            "profile_350m_24l": [],
            "trained_ablation": {},
        }

    if not args.skip_350m_profile and not report.get("profile_350m_24l"):
        print("\n=== [Part 1/2] Profiling 24-Layer medium_350m (L=1024, BF16, No-Ckpt) Wall-Clock & Param Ratios ===", flush=True)
        report["profile_350m_24l"] = profile_350m_wallclock_ratios(
            device=device, seq_len=1024, micro_batch=1, grad_checkpointing=False
        )
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if args.profile_only:
        print("Saved 350M profile to:", args.out)
        return

    print(f"\n=== [Part 2/2] Running {args.n_layers}-Layer WikiText-2 + S_5 OOD Stride Ablation (strides 1, 2, 3, 4 vs Mamba-2) ===", flush=True)
    dataset, used_real_wt = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=8192, min_tokens=2_400_000, split="train"
    )
    val_dataset, _ = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=8192, min_tokens=300_000, split="validation"
    )
    report["used_real_wikitext"] = used_real_wt

    variants = [
        "mamba2_bulk_only",
        "full_edge_stride1",
        "hybrid_edge_stride2",
        "hybrid_edge_stride3",
        "hybrid_edge_stride4",
    ]
    for vk in variants:
        if vk in report["trained_ablation"]:
            print(f"Skipping already-completed {vk}", flush=True)
            continue
        res = train_and_eval_stride_variant(
            variant_key=vk,
            seed=args.seed,
            dataset=dataset,
            val_dataset=val_dataset,
            n_layers=args.n_layers,
            d_model=args.d_model,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            device=device,
            amp_dtype=amp_dtype,
        )
        mamba_sec = report["trained_ablation"].get("mamba2_bulk_only", {}).get("train_sec") or res["train_sec"]
        mamba_gpu_sec = report["trained_ablation"].get("mamba2_bulk_only", {}).get("gpu_compute_sec") or res["gpu_compute_sec"]
        res["wall_ratio_vs_mamba2"] = round(res["train_sec"] / mamba_sec, 3)
        res["gpu_ratio_vs_mamba2"] = round(res["gpu_compute_sec"] / max(1e-3, mamba_gpu_sec), 3)
        report["trained_ablation"][vk] = res
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print("\n=== Hybrid-Edge Stride Ablation Complete! Saved:", args.out, "===", flush=True)


if __name__ == "__main__":
    main()
