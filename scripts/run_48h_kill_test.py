#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1: 48-Hour 'Kill-or-Keep' Real-Data Gate on NVIDIA GeForce RTX 5070 (12 GB, Native BF16 + Triton 3.6).

Trains matched 4-layer d=256 (~8M param) models head-to-head in native BF16 on real Salesforce/WikiText English
tokens interleaved with S_5 variable-swap commands + adversarial false-alarm prefixes (L_train = 512):
  1. Mamba-2 (Dissipative Bulk Only — Dao & Gu, ICML 2024)
  2. Gated DeltaNet (n_h = 1 Householder + decay — Yang et al., ICLR 2025)
  3. DeltaProduct (n_h = 4 Householder reflections in shared state — Siems et al., NeurIPS 2025)
  4. Edge-SSM w/o Commutator Gate (Ablation: use_commutator_gate=False)
  5. Commutator-Edge-SSM (Ours: Mamba-2 Bulk + Commutator-Gated SO(8) Edge Registers, Triton C=64)

Evaluates zero-shot OOD state-tracking accuracy at L = 512 (1x), 1024 (2x), 2048 (4x), 4096 (8x), and 8192 (16x!)
AND natural-language WikiText cross-entropy perplexity, then outputs an automated KEEP / KILL verdict.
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
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, HybridCommutatorLM
from commutator_ssm.baselines import build_mamba2_baseline, DeltaProductLM
from commutator_ssm.tasks import InterleavedS5LanguageDataset
from commutator_ssm.triton_scan import HAS_TRITON


def compute_dual_objective_loss(
    logits: torch.Tensor, lm_targets: torch.Tensor, state_targets: torch.Tensor, state_weight: float = 3.0
) -> tuple[torch.Tensor, float, float]:
    """
    Fair multi-task loss used identically across ALL models:
      Separately averages cross-entropy over natural-language tokens (~460/seq) and S_5 query tokens (~3-5/seq)
      so neither objective is diluted 150:1 by raw token frequency!
    """
    V = logits.size(-1)
    # Cast logits to FP32 before cross-entropy (standard Llama-3 / Mamba-2 guard): in 7-bit BF16,
    # logit margins > 5.6 round softmax p -> 1.0000 (zeroing gradients before generator angles reach 90.00 deg)!
    flat_logits = logits.float().view(-1, V)
    lm_loss = F.cross_entropy(flat_logits, lm_targets.view(-1), ignore_index=-100)
    st_mask = state_targets != -100
    if st_mask.any():
        st_loss = F.cross_entropy(flat_logits, state_targets.view(-1), ignore_index=-100)
    else:
        st_loss = logits.sum() * 0.0
    total = lm_loss + state_weight * st_loss
    return total, float(lm_loss.detach().item()), float(st_loss.detach().item())


@torch.no_grad()
def evaluate_model(
    model,
    dataset: InterleavedS5LanguageDataset,
    device,
    amp_dtype,
    eval_lengths=(512, 1024, 2048, 4096, 8192),
):
    model.eval()
    rng = np.random.default_rng(12345)
    results = {}
    for L in eval_lengths:
        bs = max(2, 16 // max(1, L // 512))
        n_batches = 12 if L <= 2048 else 8
        total_st_correct, total_st_count = 0, 0
        total_lm_nll, total_lm_count = 0.0, 0
        for _ in range(n_batches):
            batch = dataset.sample_batch(
                batch_size=bs,
                seq_len=L,
                rng=rng,
                min_query_gap=24,
                max_query_gap=64,
            )
            inp = torch.from_numpy(batch["input_ids"]).to(device)
            lm_t = torch.from_numpy(batch["lm_targets"]).to(device)
            st_t = torch.from_numpy(batch["state_targets"]).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, _ = model(inp)

            # Score strictly on the long-horizon tail half [L // 2 : L] (zero answer tokens ever appear in inp!)
            half = L // 2
            st_tail = st_t[:, half:]
            st_mask = st_tail != -100
            if st_mask.any():
                ans_slice = logits[:, half:, dataset.tok_ans : dataset.tok_ans + 5]
                preds = ans_slice.argmax(dim=-1) + dataset.tok_ans
                total_st_correct += int((preds[st_mask] == st_tail[st_mask]).sum().item())
                total_st_count += int(st_mask.sum().item())

            lm_mask = lm_t != -100
            if lm_mask.any() and L == 512:
                nll = F.cross_entropy(
                    logits[:, :, : dataset.base_vocab_size][lm_mask].float(),
                    lm_t[lm_mask],
                    reduction="sum",
                )
                total_lm_nll += float(nll.item())
                total_lm_count += int(lm_mask.sum().item())

        acc = 100.0 * total_st_correct / max(1, total_st_count)
        results[f"acc_L{L}"] = round(acc, 2)
        if L == 512 and total_lm_count > 0:
            results["wikitext_ppl"] = round(math.exp(min(20.0, total_lm_nll / total_lm_count)), 2)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run 48-Hour Kill-or-Keep Real-Data PyTorch Gate")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--base-vocab", type=int, default=8192)
    parser.add_argument("--out", type=str, default="results/kill_test_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Device] {device} | GPU: {gpu_name} | AMP: {amp_dtype} | HAS_TRITON: {HAS_TRITON}", flush=True)

    dataset, used_real_wikitext = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=args.base_vocab, min_tokens=2_400_000, split="train"
    )
    val_dataset, _ = InterleavedS5LanguageDataset.from_wikitext_or_synthetic(
        base_vocab_size=args.base_vocab, min_tokens=300_000, split="validation"
    )
    print(
        f"[Dataset] Real WikiText={used_real_wikitext} | TrainToks={len(dataset.text_tokens):,d} "
        f"| HeldOutValToks={len(val_dataset.text_tokens):,d} | Vocab={dataset.total_vocab_size}",
        flush=True,
    )

    cfg = ModelConfig.preset("killtest_8m", vocab_size=dataset.total_vocab_size)
    cfg.phrase_ema_decay = 0.05  # sharp 2-token ordered phrase window minimizing adjacent-swap cross-talk

    cfg_no_comm = ModelConfig.preset("killtest_8m", vocab_size=dataset.total_vocab_size)
    cfg_no_comm.phrase_ema_decay = 0.05
    cfg_no_comm.use_commutator_gate = False

    models = {
        "mamba2_bulk_only": build_mamba2_baseline(cfg),
        "gated_deltanet_nh1": DeltaProductLM(cfg, n_householder=1),
        "deltaproduct_nh4": DeltaProductLM(cfg, n_householder=4),
        "edge_ssm_no_commutator": HybridCommutatorLM(cfg_no_comm),
        "commutator_edge_ssm": HybridCommutatorLM(cfg),
    }

    report = {
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "has_triton": HAS_TRITON,
        "used_real_wikitext": used_real_wikitext,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len_train": args.seq_len,
        "models": {},
    }

    for name, model in models.items():
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005, betas=(0.9, 0.95))
        warmup_steps = min(150, max(10, args.steps // 10))
        rng = np.random.default_rng(42)
        t0 = time.time()
        print(f"\n=== Training {name} ({model.num_parameters():,d} params) ===", flush=True)

        model.train()
        for step in range(1, args.steps + 1):
            # Cosine LR schedule with linear warmup
            if step <= warmup_steps:
                lr_cur = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
                lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            # Identical 3-stage swap-density curriculum across ALL 5 models:
            # breaks k-swap non-abelian gradient plateau early, then trains for 1,800+ steps at full density!
            if step <= int(0.12 * args.steps):
                sp, fap = 0.006, 0.005
            elif step <= int(0.28 * args.steps):
                sp, fap = 0.018, 0.012
            else:
                sp, fap = 0.040, 0.020

            batch = dataset.sample_batch(
                batch_size=args.batch_size,
                seq_len=args.seq_len,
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
                    ramp = max(0.0, min(1.0, (step - 0.30 * args.steps) / max(1.0, 0.20 * args.steps)))
                    g_l1 = 0.004 + 0.116 * ramp
                    loss = loss + g_l1 * model.last_gate_activity
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(1, args.steps // 5) == 0 or step == 1:
                print(
                    f"  step {step:5d}/{args.steps} | total={loss.item():.4f} "
                    f"(lm={lm_l:.3f}, s5={st_l:.3f}) | lr={lr_cur:.2e} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        # Evaluate strictly on HELD-OUT unseen WikiText-2 validation split!
        metrics = evaluate_model(model, val_dataset, device, amp_dtype)
        metrics["params"] = model.num_parameters()
        metrics["train_sec"] = round(time.time() - t0, 1)
        if device.type == "cuda":
            metrics["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        report["models"][name] = metrics
        print(f"  [Eval {name}] {metrics}", flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m_mamba = report["models"]["mamba2_bulk_only"]
    m_dp = report["models"]["deltaproduct_nh4"]
    m_ours = report["models"]["commutator_edge_ssm"]

    ood_8x_pass = m_ours["acc_L4096"] >= 92.0 and (m_ours["acc_L4096"] - m_dp["acc_L4096"] >= 20.0)
    ppl_pass = m_ours.get("wikitext_ppl", 0) <= m_mamba.get("wikitext_ppl", 1e9) * 1.05
    report["verdict"] = "KEEP_PROCEED_TO_STAGE_2" if (ood_8x_pass and ppl_pass) else "INVESTIGATE_OR_PIVOT"
    print(f"\n================ AUTOMATED 48H GATE VERDICT: {report['verdict']} ================", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved report to:", args.out, flush=True)


if __name__ == "__main__":
    main()
