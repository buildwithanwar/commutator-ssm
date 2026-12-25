#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete Local RTX 5070 Multi-Seed Benchmark (Table 1: 6 Models x 3 Seeds) + Surgical Ablations (Table 4).

Models compared head-to-head on real Salesforce/WikiText-2 + S_5 swaps + adversarial false-alarm prefixes:
  1. mamba2_bulk_only        — Diagonal/SSD dissipative bulk (Dao & Gu, ICML 2024)
  2. gated_deltanet_nh1      — Rank-1 Householder delta rule (Yang et al., ICLR 2025)
  3. deltaproduct_nh4        — Rank-4 Householder product in shared matrix (Siems et al., NeurIPS 2025)
  4. pd_ssm_neurips25        — Column-one-hot x Complex-diagonal sparse FSA SSM (Terzic et al., NeurIPS 2025)
  5. direct_lie_so8_no_comm  — Un-gated 1st-order Lie-SO(8) scan (Sung 2026 / Jia 2026 open-vocab regime)
  6. commutator_edge_ssm     — Ours: Mamba-2 Bulk + Pure-Commutator SO(8) Edge + Rank-1 Collinear Carrier

Surgical Table 4 Ablations (seed=42, matched 2,500 steps):
  A. full_commutator_edge_M4          (reuses commutator_edge_ssm seed=42)
  B. ablation_no_commutator_gate      (reuses direct_lie_so8_no_comm seed=42)
  C. ablation_no_collinear_carrier    (X_0 = 0; tests Theorem 1 vs. Jia 2026 commutator saddle)
  D. ablation_parasitic_additive_edge (+ b_t injected into SO(8) edge; tests Howe 2026 parasitic pathway)
  E. ablation_single_slot_M1          (M = 1 SO(8) register instead of M = 4 vMF-routed slots)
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
from commutator_ssm.baselines import build_mamba2_baseline, DeltaProductLM, PDSSMLM
from commutator_ssm.tasks import InterleavedS5LanguageDataset
from commutator_ssm.triton_scan import HAS_TRITON
from run_48h_kill_test import compute_dual_objective_loss, evaluate_model


def build_model_by_key(key: str, vocab_size: int) -> torch.nn.Module:
    cfg = ModelConfig.preset("killtest_8m", vocab_size=vocab_size)
    cfg.phrase_ema_decay = 0.05

    if key == "mamba2_bulk_only":
        return build_mamba2_baseline(cfg)
    if key == "gated_deltanet_nh1":
        return DeltaProductLM(cfg, n_householder=1)
    if key == "deltaproduct_nh4":
        return DeltaProductLM(cfg, n_householder=4)
    if key == "pd_ssm_neurips25":
        return PDSSMLM(cfg)
    if key == "direct_lie_so8_no_comm":
        cfg.use_commutator_gate = False
        return HybridCommutatorLM(cfg)
    if key == "commutator_edge_ssm":
        return HybridCommutatorLM(cfg)
    if key == "ablation_no_collinear_carrier":
        cfg.use_commutator_gate = True
        cfg.use_collinear_carrier = False
        return HybridCommutatorLM(cfg)
    if key == "ablation_parasitic_additive_edge":
        cfg.use_commutator_gate = True
        cfg.use_collinear_carrier = True
        cfg.inject_additive_into_edge = True
        return HybridCommutatorLM(cfg)
    if key == "ablation_single_slot_M1":
        cfg.n_edge_slots = 1
        return HybridCommutatorLM(cfg)
    raise ValueError(f"Unknown model key: {key}")


def train_and_eval_one(
    key: str,
    seed: int,
    dataset: InterleavedS5LanguageDataset,
    val_dataset: InterleavedS5LanguageDataset,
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

    model = build_model_by_key(key, dataset.total_vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.005, betas=(0.9, 0.95))
    warmup_steps = min(150, max(10, steps // 10))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    print(f"\n=== [{key} | seed={seed}] ({model.num_parameters():,d} params) ===", flush=True)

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

        if step % max(1, steps // 5) == 0 or step == 1:
            print(
                f"  step {step:5d}/{steps} | total={loss.item():.4f} "
                f"(lm={lm_l:.3f}, s5={st_l:.3f}) | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    metrics = evaluate_model(model, val_dataset, device, amp_dtype)
    metrics["params"] = model.num_parameters()
    metrics["train_sec"] = round(time.time() - t0, 1)
    if device.type == "cuda":
        metrics["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    print(f"  [DONE {key} | seed={seed}] {metrics}", flush=True)

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def summarize_table1(runs: dict, table1_keys: list[str], seeds: list[int]) -> dict:
    summary = {}
    metric_names = ["acc_L512", "acc_L1024", "acc_L2048", "acc_L4096", "acc_L8192", "wikitext_ppl"]
    for k in table1_keys:
        avail = [runs[f"{k}__seed{s}"] for s in seeds if f"{k}__seed{s}" in runs]
        if not avail:
            continue
        row = {
            "n_seeds": len(avail),
            "params": avail[0]["params"],
            "mean_train_sec": round(float(np.mean([r["train_sec"] for r in avail])), 1),
            "peak_vram_mb": max(r.get("peak_vram_mb", 0.0) for r in avail),
        }
        for mn in metric_names:
            vals = [r[mn] for r in avail if mn in r]
            if vals:
                row[f"{mn}_mean"] = round(float(np.mean(vals)), 2)
                row[f"{mn}_std"] = round(float(np.std(vals, ddof=0)), 2)
        summary[k] = row
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--base-vocab", type=int, default=8192)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--skip-extra-ablations", action="store_true")
    parser.add_argument("--out", type=str, default="results/table1_multiseed_and_table4_ablations.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Suite] Device={device} | GPU={gpu_name} | AMP={amp_dtype} | TRITON={HAS_TRITON} | Seeds={seeds}", flush=True)

    dataset, used_real_wt = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=args.base_vocab, min_tokens=2_400_000, split="train"
    )
    val_dataset, _ = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=args.base_vocab, min_tokens=300_000, split="validation"
    )

    table1_keys = [
        "mamba2_bulk_only",
        "gated_deltanet_nh1",
        "deltaproduct_nh4",
        "pd_ssm_neurips25",
        "direct_lie_so8_no_comm",
        "commutator_edge_ssm",
    ]
    extra_ablation_keys = [] if args.skip_extra_ablations else [
        "ablation_no_collinear_carrier",
        "ablation_parasitic_additive_edge",
        "ablation_single_slot_M1",
    ]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "gpu_name": gpu_name,
            "amp_dtype": str(amp_dtype),
            "has_triton": HAS_TRITON,
            "used_real_wikitext": used_real_wt,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len_train": args.seq_len,
            "seeds": seeds,
            "runs": {},
            "table1_summary": {},
            "table4_ablations_seed42": {},
        }

    # Execution order:
    #   1. Seed 42 across all 6 Table-1 models + 3 surgical Table-4 ablations (delivers full Table 1 + Table 4 first!)
    #   2. Remaining seeds (43, 44) across all 6 Table-1 models (completes 3-seed mean ± std error bars!)
    schedule = [(k, seeds[0]) for k in table1_keys] + [(ak, seeds[0]) for ak in extra_ablation_keys]
    for s in seeds[1:]:
        for k in table1_keys:
            schedule.append((k, s))

    suite_t0 = time.time()
    for idx, (k, s) in enumerate(schedule, 1):
        run_id = f"{k}__seed{s}"
        if run_id in state["runs"]:
            print(f"[{idx}/{len(schedule)}] Skipping already-completed {run_id}", flush=True)
            continue
        print(f"\n[{idx}/{len(schedule)}] Starting {run_id} (suite elapsed={(time.time()-suite_t0)/60.0:.1f}m)", flush=True)
        res = train_and_eval_one(
            key=k,
            seed=s,
            dataset=dataset,
            val_dataset=val_dataset,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            device=device,
            amp_dtype=amp_dtype,
        )
        state["runs"][run_id] = res
        state["table1_summary"] = summarize_table1(state["runs"], table1_keys, seeds)
        s0 = seeds[0]
        state["table4_ablations_seed42"] = {
            "full_commutator_edge_M4": state["runs"].get(f"commutator_edge_ssm__seed{s0}"),
            "w_o_commutator_gate_sung_jia": state["runs"].get(f"direct_lie_so8_no_comm__seed{s0}"),
            "w_o_collinear_carrier_X0": state["runs"].get(f"ablation_no_collinear_carrier__seed{s0}"),
            "with_parasitic_additive_edge_bt": state["runs"].get(f"ablation_parasitic_additive_edge__seed{s0}"),
            "single_slot_M1": state["runs"].get(f"ablation_single_slot_M1__seed{s0}"),
        }
        state["total_suite_minutes"] = round((time.time() - suite_t0) / 60.0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    print(f"\n=== ALL {len(schedule)} RUNS COMPLETED IN {(time.time()-suite_t0)/60.0:.2f} MIN ===", flush=True)
    print("Saved complete Table 1 + Table 4 report to:", args.out, flush=True)


if __name__ == "__main__":
    main()
