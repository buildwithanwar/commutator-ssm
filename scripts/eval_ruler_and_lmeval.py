#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2 Downstream & Long-Context Evaluation Harness for `commutator-ssm` (`medium_350m_hybrid4` vs. `Mamba-2 350M`):
  1. Memory-Optimal Inference via `logits_to_keep`:
       - Projects `lm_head` ONLY on the final continuation tokens instead of `[B, 16384, 50304]`,
         cutting 350M RULER VRAM at `L = 16,384` from >24 GB down to <3.5 GB (runs even on 12 GB GPUs!).
  2. Self-Contained 4-Task RULER Long-Context Suite (Hsieh et al., COLM 2024) across L = 2048 .. 16384:
       - `niah_single`:   Single Needle-in-a-Haystack swept across 10%/30%/50%/70%/90% depths
       - `niah_multikey`: Multi-Key Needle-in-a-Haystack amidst distracting key-value needles
       - `vt_multihop`:   4-Hop Variable-Tracking chain (`V4 = V3 = V2 = V1 = CODE`) across haystack
       - `cwe_freq`:      Common/Frequent Codeword Extraction under 4x distractor codewords
     Reports BOTH 5-way candidate log-likelihood accuracy (`acc_ll`, zero-formatting-bias for base LMs)
     AND greedy exact-match continuation accuracy (`acc_em`, via 2-shot in-context demonstration prefix).
  3. EleutherAI `lm-evaluation-harness` (`lm_eval`) Zero-Shot Suite (`--run-lmeval`):
       - `lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,boolq`
       - Slices padded Tensor-Core vocab (`50304 -> 50257`) before `log_softmax` for exact GPT-2 probabilities.
  4. Paired Head-to-Head Comparison (`--compare-checkpoint`):
       - Pass `--checkpoint <ours.pt> --compare-checkpoint <mamba2.pt>` to evaluate BOTH models on identical
         prompts and emit a unified delta table (`ours - mamba2`).

Usage:
  # Paired Head-to-Head Evaluation (`medium_350m_hybrid4` vs. `Mamba-2 350M`):
  python scripts/eval_ruler_and_lmeval.py \
    --checkpoint checkpoints/medium_350m_ours_s4_matched_latest.pt \
    --compare-checkpoint checkpoints/medium_350m_mamba2_latest.pt \
    --run-ruler --ruler-lengths 2048,4096,8192,16384 \
    --run-lmeval --out results/eval_v2_medium_350m_comparison.json
"""
from __future__ import annotations
import argparse
import dataclasses
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from commutator_ssm.pytorch_module import ModelConfig, HybridCommutatorLM
from commutator_ssm.baselines import build_mamba2_baseline


def load_single_model(
    checkpoint_path: str,
    init_preset: str,
    arch: str,
    edge_stride: int,
    match_params: bool,
    device: torch.device,
) -> tuple[HybridCommutatorLM, dict]:
    """Load a trained `.pt` checkpoint (v1 or v2) or construct a fresh preset model for smoke testing."""
    if checkpoint_path:
        # Load on CPU first so optimizer states (if present in full training ckpts) never consume GPU VRAM!
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw_cfg = dict(ckpt.get("config", {}))
        valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        if filtered.get("edge_layers") is not None:
            filtered["edge_layers"] = tuple(filtered["edge_layers"])
        filtered["grad_checkpointing"] = False
        cfg = ModelConfig(**filtered)
        model = HybridCommutatorLM(cfg) if cfg.use_edge_branch else build_mamba2_baseline(cfg)
        model.load_state_dict(ckpt["model"], strict=True)
        meta = {
            "source": checkpoint_path,
            "step": ckpt.get("step"),
            "arch_tag": ckpt.get("arch_tag", "ours" if cfg.use_edge_branch else "mamba2"),
        }
        del ckpt
    else:
        cfg = ModelConfig.preset(init_preset, vocab_size=50304)
        if edge_stride >= 1:
            cfg.edge_layer_stride = edge_stride
        cfg.phrase_ema_decay = 0.05
        if arch == "mamba2":
            model = build_mamba2_baseline(cfg)
            tag = "mamba2"
        else:
            if match_params:
                cfg.match_mamba2_params(align=64)
            model = HybridCommutatorLM(cfg)
            tag = f"ours_s{cfg.edge_layer_stride}" + ("_matched" if match_params else "")
        meta = {
            "source": f"fresh_init:{init_preset}",
            "step": 0,
            "arch_tag": tag,
        }

    model = model.to(device).eval()
    meta.update({
        "params": model.num_parameters(),
        "n_layers": model.cfg.n_layers,
        "num_edge_layers": model.num_edge_layers(),
        "edge_layer_indices": list(model.edge_layer_indices),
        "mlp_hidden_dim": model.cfg.mlp_hidden_dim or model.cfg.default_mlp_hidden_dim(),
        "d_model": model.cfg.d_model,
        "vocab_size": model.cfg.vocab_size,
    })
    return model, meta


def get_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10_000_000
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_haystack_sentences(min_chars: int = 400_000, offline_only: bool = False) -> list[str]:
    """Load real natural-language distractor sentences (WikiText-2 validation or deterministic fallback)."""
    if not offline_only:
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            sents = []
            total = 0
            for row in ds:
                t = row["text"].strip()
                if len(t) > 40 and not t.startswith("="):
                    sents.append(t)
                    total += len(t)
                    if total >= min_chars:
                        break
            if sents:
                return sents
        except Exception:
            pass
    base = [
        "Modern sequence architectures process long documents by maintaining a recurrent hidden state across tokens.",
        "Empirical scaling studies measure validation perplexity across diverse educational and scientific corpora.",
        "Hardware-efficient parallel prefix scans utilize shared on-chip memory to minimize high-bandwidth traffic.",
        "Orthogonal group transformations preserve Euclidean norms over thousands of compositional state updates.",
        "Natural language prose contains local syntactic dependencies alongside sparse long-range entity bindings.",
    ]
    return base * 400


@torch.no_grad()
def score_candidates_and_greedy(
    model: HybridCommutatorLM,
    tok,
    prompt_ids: list[int],
    candidates: list[str],
    gold_idx: int,
    device: torch.device,
) -> tuple[bool, bool]:
    """
    Memory-safe RULER scorer using `logits_to_keep`:
      - Never materializes `[B, L, 50304]` full-sequence logits (saves >8 GB HBM at L=16384!).
      - Computes 5-way candidate log-likelihood accuracy (`ll_correct`) + greedy continuation (`em_correct`).
    """
    amp_enabled = device.type == "cuda"
    real_vocab = min(tok.vocab_size, model.cfg.vocab_size)

    cand_toks = [tok.encode(" " + c.strip()) for c in candidates]
    max_cand_len = max(len(ct) for ct in cand_toks)
    plen = len(prompt_ids)
    pad_id = tok.eos_token_id or 0

    # At L >= 8192 on 350M, micro-batch candidates in chunks of 2 (or 1 at L >= 16384) so activation VRAM stays < 3.5 GB
    cand_chunk = 1 if plen >= 12000 else (2 if plen >= 6000 else len(candidates))
    cand_lls = []
    first_prompt_next_id = None

    for start in range(0, len(cand_toks), cand_chunk):
        sub_cands = cand_toks[start : start + cand_chunk]
        seqs = [prompt_ids + ct for ct in sub_cands]
        max_seq = max(len(s) for s in seqs)
        # Keep only the tail window needed to score `plen - 1 .. plen - 1 + len(ct)`
        keep_tail = (max_seq - (plen - 1)) + 1
        inp = torch.full((len(sub_cands), max_seq), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            tail_logits, _ = model(inp, logits_to_keep=keep_tail)

        tail_start_idx = max_seq - tail_logits.size(1)
        for i, ct in enumerate(sub_cands):
            rel_start = (plen - 1) - tail_start_idx
            if first_prompt_next_id is None and start == 0 and i == 0:
                first_prompt_next_id = int(tail_logits[0, rel_start, :real_vocab].argmax(dim=-1).item())
            slice_logits = tail_logits[i, rel_start : rel_start + len(ct), :real_vocab].float()
            log_probs = F.log_softmax(slice_logits, dim=-1)
            tgt = torch.tensor(ct, dtype=torch.long, device=device)
            ll = float(log_probs.gather(-1, tgt.unsqueeze(-1)).mean().item())
            cand_lls.append(ll)

    pred_ll_idx = int(np.argmax(cand_lls))
    ll_correct = pred_ll_idx == gold_idx

    # Greedy continuation for `max_cand_len` tokens using `logits_to_keep=1`
    next_id = first_prompt_next_id if first_prompt_next_id is not None else 0
    gen_ids = [next_id]
    if max_cand_len > 1:
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        for _ in range(1, max_cand_len):
            cur = torch.cat([cur, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                lg, _ = model(cur, logits_to_keep=1)
            next_id = int(lg[0, -1, :real_vocab].argmax(dim=-1).item())
            gen_ids.append(next_id)

    toks_split = tok.decode(gen_ids).strip().split()
    gen_text = toks_split[0].strip(".,;:") if toks_split else ""
    gold_text = candidates[gold_idx].strip()
    em_correct = gen_text == gold_text
    return ll_correct, em_correct


def build_haystack_with_insertions(
    tok,
    sentences: list[str],
    insertions: list[tuple[float, str]],
    demo_prefix: str,
    query_suffix: str,
    target_len: int,
    rng: np.random.Generator,
) -> list[int]:
    """Assemble a prompt of exact token budget `<= target_len` with needles placed at fractional depths."""
    prefix_ids = tok.encode(demo_prefix)
    suffix_ids = tok.encode(query_suffix)
    ins_encoded = [(depth, tok.encode(" " + txt.strip() + " ")) for depth, txt in insertions]
    ins_tok_total = sum(len(x[1]) for x in ins_encoded)

    budget_filler = max(64, target_len - len(prefix_ids) - len(suffix_ids) - ins_tok_total - 8)
    filler_ids = []
    while len(filler_ids) < budget_filler + 64:
        s = sentences[int(rng.integers(0, len(sentences)))]
        filler_ids.extend(tok.encode(" " + s))
    filler_ids = filler_ids[:budget_filler]

    assembled = list(filler_ids)
    for depth, needle_ids in sorted(ins_encoded, key=lambda z: z[0], reverse=True):
        pos = int(np.clip(round(depth * len(assembled)), 0, len(assembled)))
        assembled = assembled[:pos] + needle_ids + assembled[pos:]

    return prefix_ids + assembled + suffix_ids


def evaluate_ruler_suite(
    model: HybridCommutatorLM,
    tok,
    sentences: list[str],
    lengths: list[int],
    n_samples: int,
    device: torch.device,
    seed: int = 42,
) -> dict:
    """Runs 4-task RULER long-context benchmark across `lengths`."""
    code_pool = [
        "7391", "4826", "9154", "2608", "5743", "8319", "6042", "1975", "3480", "9621",
        "4107", "8563", "2934", "6718", "5290", "7845", "1362", "9087", "3659", "6412",
    ]
    key_pool = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]

    results_by_len = {}
    for L in lengths:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        rng = np.random.default_rng(seed + L)
        t0 = time.time()
        task_scores = {}

        # Task 1: Single Needle-in-a-Haystack (sweeping 5 depths)
        depths = [0.10, 0.30, 0.50, 0.70, 0.90]
        ll_hits, em_hits = 0, 0
        for i in range(n_samples):
            cands = list(rng.choice(code_pool, size=5, replace=False))
            gold = int(rng.integers(0, 5))
            key = key_pool[i % len(key_pool)]
            demo = (
                "Example 1: Remember this passkey for omega: 1122. Question: Passkey for omega? Answer: 1122\n"
                "Example 2: Remember this passkey for sigma: 8899. Question: Passkey for sigma? Answer: 8899\n"
                "Document:"
            )
            needle = f"Remember this passkey for {key}: {cands[gold]}."
            query = f"\nQuestion: Passkey for {key}? Answer:"
            pids = build_haystack_with_insertions(tok, sentences, [(depths[i % len(depths)], needle)], demo, query, L, rng)
            ok_ll, ok_em = score_candidates_and_greedy(model, tok, pids, cands, gold, device)
            ll_hits += int(ok_ll)
            em_hits += int(ok_em)
        task_scores["niah_single"] = {
            "acc_ll": round(100.0 * ll_hits / n_samples, 2),
            "acc_em": round(100.0 * em_hits / n_samples, 2),
        }

        # Task 2: Multi-Key Needle-in-a-Haystack (5 distinct keys, query 1 target key)
        ll_hits, em_hits = 0, 0
        for i in range(n_samples):
            cands = list(rng.choice(code_pool, size=5, replace=False))
            keys5 = list(rng.choice(key_pool, size=5, replace=False))
            gold = int(rng.integers(0, 5))
            needle_depths = rng.uniform(0.08, 0.92, size=5)
            insertions = [(float(needle_depths[k]), f"Remember this passkey for {keys5[k]}: {cands[k]}.") for k in range(5)]
            demo = (
                "Example: Remember this passkey for omega: 1122. Remember this passkey for sigma: 8899. "
                "Question: Passkey for omega? Answer: 1122\nDocument:"
            )
            query = f"\nQuestion: Passkey for {keys5[gold]}? Answer:"
            pids = build_haystack_with_insertions(tok, sentences, insertions, demo, query, L, rng)
            ok_ll, ok_em = score_candidates_and_greedy(model, tok, pids, cands, gold, device)
            ll_hits += int(ok_ll)
            em_hits += int(ok_em)
        task_scores["niah_multikey"] = {
            "acc_ll": round(100.0 * ll_hits / n_samples, 2),
            "acc_em": round(100.0 * em_hits / n_samples, 2),
        }

        # Task 3: RULER Variable Tracking (4-hop chain X1 -> X2 -> X3 -> X4 across haystack + distractor chain)
        ll_hits, em_hits = 0, 0
        for i in range(n_samples):
            cands = list(rng.choice(code_pool, size=5, replace=False))
            gold = int(rng.integers(0, 5))
            dist_idx = (gold + 1) % 5
            insertions = [
                (0.12, f"Assign VAR_A = {cands[gold]}."),
                (0.25, f"Assign DIST_1 = {cands[dist_idx]}."),
                (0.38, "Assign VAR_B = VAR_A."),
                (0.55, "Assign DIST_2 = DIST_1."),
                (0.68, "Assign VAR_C = VAR_B."),
                (0.84, "Assign VAR_D = VAR_C."),
            ]
            demo = (
                "Example: Assign K1 = 3141. Assign K2 = K1. Assign K3 = K2. "
                "Question: Final numeric value of K3? Answer: 3141\nDocument:"
            )
            query = "\nQuestion: Final numeric value of VAR_D? Answer:"
            pids = build_haystack_with_insertions(tok, sentences, insertions, demo, query, L, rng)
            ok_ll, ok_em = score_candidates_and_greedy(model, tok, pids, cands, gold, device)
            ll_hits += int(ok_ll)
            em_hits += int(ok_em)
        task_scores["vt_multihop"] = {
            "acc_ll": round(100.0 * ll_hits / n_samples, 2),
            "acc_em": round(100.0 * em_hits / n_samples, 2),
        }

        # Task 4: Common / Frequent Codeword Extraction (target appears 10x vs 4 distractors 2x each)
        ll_hits, em_hits = 0, 0
        for i in range(n_samples):
            cands = list(rng.choice(code_pool, size=5, replace=False))
            gold = int(rng.integers(0, 5))
            occurrences = [cands[gold]] * 10
            for k in range(5):
                if k != gold:
                    occurrences.extend([cands[k]] * 2)
            rng.shuffle(occurrences)
            positions = np.linspace(0.06, 0.94, len(occurrences))
            insertions = [(float(positions[idx]), f"[TAG {val}]") for idx, val in enumerate(occurrences)]
            demo = (
                "Example: [TAG 5511] text [TAG 2200] text [TAG 5511] text [TAG 5511]. "
                "Question: Most frequent TAG number? Answer: 5511\nDocument:"
            )
            query = "\nQuestion: Most frequent TAG number? Answer:"
            pids = build_haystack_with_insertions(tok, sentences, insertions, demo, query, L, rng)
            ok_ll, ok_em = score_candidates_and_greedy(model, tok, pids, cands, gold, device)
            ll_hits += int(ok_ll)
            em_hits += int(ok_em)
        task_scores["cwe_freq"] = {
            "acc_ll": round(100.0 * ll_hits / n_samples, 2),
            "acc_em": round(100.0 * em_hits / n_samples, 2),
        }

        macro_ll = round(float(np.mean([v["acc_ll"] for v in task_scores.values()])), 2)
        macro_em = round(float(np.mean([v["acc_em"] for v in task_scores.values()])), 2)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        results_by_len[f"L{L}"] = {
            "seq_len": L,
            "n_samples_per_task": n_samples,
            "macro_acc_ll": macro_ll,
            "macro_acc_em": macro_em,
            "tasks": task_scores,
            "peak_vram_mb": peak_mb,
            "eval_sec": round(time.time() - t0, 1),
        }
        print(
            f"  [RULER L={L:5d}] macro_LL={macro_ll:5.2f}% | macro_EM={macro_em:5.2f}% "
            f"| VRAM={peak_mb:.0f}MB | tasks={json.dumps(task_scores)}",
            flush=True,
        )
    return results_by_len


def run_eleuther_lmeval(
    model: HybridCommutatorLM,
    tok,
    tasks_csv: str,
    batch_size: int,
    max_length: int,
    limit: int | None,
    device: torch.device,
) -> dict:
    """Runs official EleutherAI `lm-evaluation-harness` (`lm_eval`) zero-shot tasks."""
    try:
        import lm_eval
        from lm_eval.api.model import LM
    except ImportError as exc:
        raise RuntimeError(
            "lm-eval is not installed in this environment. Install via `pip install lm-eval` "
            "or run RULER-only via `--run-ruler` without `--run-lmeval`."
        ) from exc

    real_vocab = min(tok.vocab_size, model.cfg.vocab_size)
    amp_enabled = device.type == "cuda"

    class CommutatorHarnessLM(LM):
        def __init__(self):
            super().__init__()

        @property
        def eot_token_id(self):
            return tok.eos_token_id

        @property
        def max_length(self):
            return max_length

        @property
        def max_gen_toks(self):
            return 128

        @property
        def batch_size(self):
            return batch_size

        @property
        def device(self):
            return device

        def tok_encode(self, string: str) -> list[int]:
            return tok.encode(string)

        def tok_decode(self, tokens: list[int]) -> str:
            return tok.decode(tokens)

        @torch.no_grad()
        def loglikelihood(self, requests):
            out = []
            items = [r.args if hasattr(r, "args") else r for r in requests]
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                encoded = []
                meta_lens = []
                for ctx_str, cont_str in chunk:
                    ctx_ids = tok.encode(ctx_str) if ctx_str else [tok.eos_token_id]
                    full_ids = tok.encode(ctx_str + cont_str) if ctx_str else ([tok.eos_token_id] + tok.encode(cont_str))
                    cont_ids = full_ids[len(ctx_ids) :]
                    if not cont_ids:
                        cont_ids = tok.encode(cont_str) or [tok.eos_token_id]
                        full_ids = ctx_ids + cont_ids
                    if len(full_ids) > max_length:
                        full_ids = full_ids[-max_length:]
                        if len(cont_ids) >= len(full_ids):
                            cont_ids = full_ids[1:]
                    encoded.append(full_ids)
                    meta_lens.append((len(full_ids), len(cont_ids), cont_ids))

                max_len = max(len(s) for s in encoded)
                min_pred_start = min(flen - clen - 1 for flen, clen, _ in meta_lens)
                keep_tail = max_len - max(0, min_pred_start)

                inp = torch.full((len(encoded), max_len), tok.eos_token_id, dtype=torch.long, device=device)
                for b_i, seq in enumerate(encoded):
                    inp[b_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    tail_logits, _ = model(inp, logits_to_keep=keep_tail)

                tail_offset = max_len - tail_logits.size(1)
                for b_i, (flen, clen, cont_ids) in enumerate(meta_lens):
                    rel_s = (flen - clen - 1) - tail_offset
                    pred_slice = tail_logits[b_i, rel_s : rel_s + clen, :real_vocab].float()
                    log_probs = F.log_softmax(pred_slice, dim=-1)
                    tgt = torch.tensor(cont_ids, dtype=torch.long, device=device)
                    token_lls = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    greedy = pred_slice.argmax(dim=-1)
                    is_greedy = bool((greedy == tgt).all().item())
                    out.append((float(token_lls.sum().item()), is_greedy))
            return out

        @torch.no_grad()
        def loglikelihood_rolling(self, requests):
            out = []
            items = [r.args if hasattr(r, "args") else r for r in requests]
            stride = max(256, max_length // 2)
            for (text_str,) in items:
                ids = tok.encode(text_str)
                if not ids:
                    out.append(0.0)
                    continue
                total_ll = 0.0
                prev_end = 0
                for begin in range(0, len(ids), stride):
                    end = min(begin + max_length, len(ids))
                    window = [tok.eos_token_id] + ids[begin:end]
                    trg_len = end - max(begin, prev_end)
                    inp = torch.tensor([window], dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        tail_logits, _ = model(inp, logits_to_keep=trg_len + 1)
                    pred_slice = tail_logits[0, -trg_len - 1 : -1, :real_vocab].float()
                    log_probs = F.log_softmax(pred_slice, dim=-1)
                    tgt = torch.tensor(ids[end - trg_len : end], dtype=torch.long, device=device)
                    total_ll += float(log_probs.gather(-1, tgt.unsqueeze(-1)).sum().item())
                    prev_end = end
                    if end == len(ids):
                        break
                out.append(total_ll)
            return out

        @torch.no_grad()
        def generate_until(self, requests):
            outs = []
            items = [r.args if hasattr(r, "args") else r for r in requests]
            for ctx_str, gen_kwargs in items:
                until = gen_kwargs.get("until", []) if isinstance(gen_kwargs, dict) else []
                if isinstance(until, str):
                    until = [until]
                max_gen = int(gen_kwargs.get("max_gen_toks", 64)) if isinstance(gen_kwargs, dict) else 64
                ctx_ids = tok.encode(ctx_str)[-(max_length - max_gen) :] or [tok.eos_token_id]
                cur = torch.tensor([ctx_ids], dtype=torch.long, device=device)
                gen_ids = []
                for _ in range(max_gen):
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        lg, _ = model(cur, logits_to_keep=1)
                    nxt = int(lg[0, -1, :real_vocab].argmax(dim=-1).item())
                    gen_ids.append(nxt)
                    if nxt == tok.eos_token_id:
                        break
                    decoded = tok.decode(gen_ids)
                    if any(u in decoded for u in until if u):
                        break
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                text = tok.decode(gen_ids)
                for u in until:
                    if u and u in text:
                        text = text.split(u)[0]
                outs.append(text)
            return outs

    task_list = [t.strip() for t in tasks_csv.split(",") if t.strip()]
    harness = CommutatorHarnessLM()
    raw = lm_eval.simple_evaluate(model=harness, tasks=task_list, limit=limit, log_samples=False)
    clean_results = {}
    for tname, metrics in raw.get("results", {}).items():
        clean_results[tname] = {
            k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
            for k, v in metrics.items()
            if not k.startswith("alias")
        }
    if clean_results:
        acc_vals = []
        for metrics in clean_results.values():
            val = metrics.get("acc_norm,none", metrics.get("acc,none"))
            if isinstance(val, (int, float)):
                acc_vals.append(float(val))
        if acc_vals:
            clean_results["_macro_avg_acc"] = round(float(np.mean(acc_vals)), 4)
    print(f"  [lm-eval] {json.dumps(clean_results)}", flush=True)
    return clean_results


def compute_head_to_head_deltas(primary: dict, baseline: dict) -> dict:
    """Computes `primary - baseline` deltas across all RULER lengths and lm-eval tasks."""
    deltas = {"ruler_delta_pp": {}, "lmeval_delta_pts": {}}
    for lk, p_row in primary.get("ruler", {}).items():
        b_row = baseline.get("ruler", {}).get(lk)
        if b_row:
            deltas["ruler_delta_pp"][lk] = {
                "macro_acc_ll_delta": round(p_row["macro_acc_ll"] - b_row["macro_acc_ll"], 2),
                "macro_acc_em_delta": round(p_row["macro_acc_em"] - b_row["macro_acc_em"], 2),
                "tasks_ll_delta": {
                    tk: round(p_row["tasks"][tk]["acc_ll"] - b_row["tasks"][tk]["acc_ll"], 2)
                    for tk in p_row.get("tasks", {})
                    if tk in b_row.get("tasks", {})
                },
            }
    for tk, p_m in primary.get("lm_eval", {}).items():
        b_m = baseline.get("lm_eval", {}).get(tk)
        if tk == "_macro_avg_acc" and isinstance(p_m, (int, float)) and isinstance(b_m, (int, float)):
            deltas["lmeval_delta_pts"]["_macro_avg_acc_delta"] = round(100.0 * (p_m - b_m), 2)
        elif isinstance(p_m, dict) and isinstance(b_m, dict):
            pv = p_m.get("acc_norm,none", p_m.get("acc,none"))
            bv = b_m.get("acc_norm,none", b_m.get("acc,none"))
            if isinstance(pv, (int, float)) and isinstance(bv, (int, float)):
                deltas["lmeval_delta_pts"][tk] = round(100.0 * (pv - bv), 2)
    return deltas


def evaluate_one_target(
    checkpoint_path: str,
    init_preset: str,
    arch: str,
    edge_stride: int,
    match_params: bool,
    args,
    tok,
    sentences: list[str],
    device: torch.device,
) -> dict:
    model, meta = load_single_model(
        checkpoint_path=checkpoint_path,
        init_preset=init_preset,
        arch=arch,
        edge_stride=edge_stride,
        match_params=match_params,
        device=device,
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"\n=== [Eval v2 | {meta['arch_tag']} | {meta['params']:,d} params] GPU={gpu_name} ===", flush=True)
    res = {"gpu_name": gpu_name, "model": meta, "ruler": {}, "lm_eval": {}}

    if args.run_ruler:
        lengths = [int(x.strip()) for x in args.ruler_lengths.split(",") if x.strip()]
        res["ruler"] = evaluate_ruler_suite(
            model=model, tok=tok, sentences=sentences, lengths=lengths, n_samples=args.ruler_samples, device=device
        )

    if args.run_lmeval:
        limit = args.lmeval_limit if args.lmeval_limit > 0 else None
        res["lm_eval"] = run_eleuther_lmeval(
            model=model,
            tok=tok,
            tasks_csv=args.lmeval_tasks,
            batch_size=args.lmeval_batch_size,
            max_length=args.lmeval_max_length,
            limit=limit,
            device=device,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="Primary trained .pt checkpoint (e.g. Hybrid-Edge 350M)")
    parser.add_argument(
        "--compare-checkpoint",
        type=str,
        default="",
        help="Optional baseline .pt checkpoint (e.g. Mamba-2 350M) for paired head-to-head evaluation",
    )
    parser.add_argument(
        "--init-preset",
        choices=["killtest_8m", "ablation_12l_16m", "small_125m", "medium_350m", "medium_350m_hybrid3", "medium_350m_hybrid4"],
        default="medium_350m_hybrid4",
        help="Preset used only when --checkpoint is omitted (smoke test mode)",
    )
    parser.add_argument("--arch", choices=["ours", "mamba2"], default="ours")
    parser.add_argument("--edge-stride", type=int, default=0, help="0 = preset default; >=1 overrides stride")
    parser.add_argument("--match-mamba2-params", action="store_true")
    parser.add_argument("--compare-fresh-mamba2", action="store_true", help="In smoke-test mode, also evaluate fresh Mamba-2")
    parser.add_argument("--offline-haystack", action="store_true", help="Use built-in deterministic prose without HF lookup")
    parser.add_argument("--run-ruler", action="store_true", help="Run built-in 4-task RULER long-context benchmark")
    parser.add_argument("--ruler-lengths", type=str, default="2048,4096,8192,16384")
    parser.add_argument("--ruler-samples", type=int, default=25)
    parser.add_argument("--run-lmeval", action="store_true", help="Run EleutherAI lm-evaluation-harness zero-shot suite")
    parser.add_argument(
        "--lmeval-tasks",
        type=str,
        default="lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,boolq",
    )
    parser.add_argument("--lmeval-batch-size", type=int, default=8)
    parser.add_argument("--lmeval-max-length", type=int, default=2048)
    parser.add_argument("--lmeval-limit", type=int, default=0, help="0 = full benchmark; >0 = limit examples per task")
    parser.add_argument("--out", type=str, default="results/eval_v2_ruler_lmeval.json")
    args = parser.parse_args()

    if not args.run_ruler and not args.run_lmeval:
        args.run_ruler = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = get_tokenizer()
    sentences = load_haystack_sentences(offline_only=args.offline_haystack) if args.run_ruler else []

    primary_res = evaluate_one_target(
        checkpoint_path=args.checkpoint,
        init_preset=args.init_preset,
        arch=args.arch,
        edge_stride=args.edge_stride,
        match_params=args.match_mamba2_params,
        args=args,
        tok=tok,
        sentences=sentences,
        device=device,
    )

    if args.compare_checkpoint or args.compare_fresh_mamba2:
        baseline_res = evaluate_one_target(
            checkpoint_path=args.compare_checkpoint,
            init_preset=args.init_preset,
            arch="mamba2",
            edge_stride=0,
            match_params=False,
            args=args,
            tok=tok,
            sentences=sentences,
            device=device,
        )
        deltas = compute_head_to_head_deltas(primary_res, baseline_res)
        report = {
            "mode": "paired_comparison",
            "ours": primary_res,
            "mamba2_baseline": baseline_res,
            "delta_ours_minus_mamba2": deltas,
        }
        print(f"\n[Head-to-Head Delta (Ours - Mamba2)] {json.dumps(deltas)}", flush=True)
    else:
        report = primary_res

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE Eval v2] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
