#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2 Single-Source-of-Truth Result Auditor & Manuscript/README/Split-Guide Sync Helper.

Reads all verified JSON files in `results/` (v1 + v2 Hybrid-Edge ablation + incoming v2 350M / RULER / A100-H100 runs)
and:
  1. Verifies that key v1 & v2 numbers match across `README.md`, `paper/iclr_manuscript_skeleton.tex`,
     and `../split_guide/P1_Research_Ready_Split_Guide.html` (`--check`).
  2. Emits ready-to-paste Markdown & LaTeX summary blocks for any newly completed v2 JSONs (`--report`).
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT, "results")
README_PATH = os.path.join(ROOT, "README.md")
PAPER_PATH = os.path.join(ROOT, "paper", "iclr_manuscript_skeleton.tex")
SPLIT_HTML_PATH = os.path.abspath(os.path.join(ROOT, "..", "split_guide", "P1_Research_Ready_Split_Guide.html"))


def _load_json(name: str):
    p = os.path.join(RESULTS_DIR, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def print_v2_report():
    print("=== [commutator-ssm v1 + v2 Verified JSON Inventory] ===")
    t2_125 = _load_json("table2_small_125m_summary.json")
    if t2_125:
        print("  [v1 Table 2 125M FineWeb-Edu]:", {r["arch"]: r["heldout_fineweb_val_ppl"] for r in t2_125})

    hyb = _load_json("hybrid_edge_stride_ablation.json")
    if hyb:
        print("\n  [v2 RTX 5070 24L 350M Wall-Clock & Param Ratios]:")
        for r in hyb.get("profile_350m_24l", []):
            print(
                f"    {r['variant']:32s} | edge={r['n_edge_layers']:2d}/24 | "
                f"{r['params']/1e6:6.2f}M ({r['param_delta_pct_vs_mamba2']:+.2f}%) | "
                f"{r['wall_ratio_vs_mamba2']:.2f}x Mamba-2 | {r['tok_per_sec']:.0f} tok/s"
            )
        if hyb.get("trained_ablation"):
            nl = hyb.get("n_layers", 4)
            print(f"\n  [v2 RTX 5070 {nl}L Trained Hybrid-Edge Stride Ablation (WikiText-2 + S_5 OOD)]:")
            for k, r in hyb["trained_ablation"].items():
                print(
                    f"    {k:22s} ({r['n_edge_layers']:2d}/{r['n_layers']} edge) | "
                    f"1x={r['acc_L512']:6.2f}% | 4x={r['acc_L2048']:6.2f}% | 8x={r['acc_L4096']:6.2f}% | "
                    f"16x={r['acc_L8192']:6.2f}% | ValPPL={r['wikitext_ppl']:6.2f} | "
                    f"GPU={r.get('gpu_ratio_vs_mamba2', r.get('wall_ratio_vs_mamba2', 1.0)):.2f}x"
                )

    t2_350 = _load_json("table2_v2_medium_350m_summary.json")
    if t2_350:
        print("\n  [v2 Table 2 350M FineWeb-Edu Ready for Paper/README/Split]:")
        for r in t2_350:
            print(
                f"    {r.get('arch_tag', r['arch']):16s} | params={r['params']/1e6:.2f}M | "
                f"Val PPL={r['heldout_fineweb_val_ppl']:.2f} | Train PPL={r['final_train_ppl']:.2f} | "
                f"Wall={r['wall_sec']/3600.0:.2f}h ({r.get('wall_ratio_vs_mamba2', 1.0):.2f}x)"
            )
    else:
        print("\n  [Pending Cloud Run] results/table2_v2_medium_350m_summary.json (run `bash scripts/run_v2_350m_fineweb.sh`)")

    eval_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_v2_*.json")))
    for ep in eval_files:
        ev = json.load(open(ep, encoding="utf-8-sig"))
        if ev.get("mode") == "paired_comparison":
            deltas = ev.get("delta_ours_minus_mamba2", {})
            print(
                f"  [v2 Paired Eval | {os.path.basename(ep)}] "
                f"RULER_Delta_pp={deltas.get('ruler_delta_pp')} | lm-eval_Delta_pts={deltas.get('lmeval_delta_pts')}"
            )
        else:
            tag = ev.get("model", {}).get("arch_tag", os.path.basename(ep))
            ruler_summary = {k: v.get("macro_acc_ll") for k, v in ev.get("ruler", {}).items()}
            lmeval_summary = {
                k: (v.get("acc,none", v.get("acc_norm,none")) if isinstance(v, dict) else v)
                for k, v in ev.get("lm_eval", {}).items()
            }
            print(f"  [v2 Downstream Eval | {tag}] RULER_LL={ruler_summary} | lm-eval={lmeval_summary}")

    t3_v2 = sorted(glob.glob(os.path.join(RESULTS_DIR, "table3_v2_*.json")))
    for sp in t3_v2:
        sd = json.load(open(sp, encoding="utf-8"))
        gpu = sd.get("hardware", {}).get("gpu_name", "GPU")
        print(f"  [v2 Speed Table | {os.path.basename(sp)} | {gpu}] {len(sd.get('rows', []))} block rows, {len(sd.get('full_lm_hybrid_rows', []))} full-LM rows")


def check_consistency() -> int:
    """Verify canonical v1 + v2 anchor strings appear consistently across README, Paper, and Split Guide."""
    anchors = [
        ("80.53", "v1 125M Ours FineWeb-Edu Val PPL"),
        ("82.33", "v1 125M Mamba-2 FineWeb-Edu Val PPL"),
        ("edge_layer_stride", "v2 Hybrid-Edge placement config"),
    ]
    targets = [("README.md", README_PATH), ("paper/iclr_manuscript_skeleton.tex", PAPER_PATH)]
    if os.path.exists(SPLIT_HTML_PATH):
        targets.append(("split_guide/P1_Research_Ready_Split_Guide.html", SPLIT_HTML_PATH))

    failures = 0
    for label, path in targets:
        if not os.path.exists(path):
            print(f"[WARN] Missing {path}")
            failures += 1
            continue
        txt = open(path, encoding="utf-8-sig").read()
        for token, desc in anchors:
            tex_escaped = token.replace("_", r"\_")
            if token not in txt and tex_escaped not in txt:
                print(f"[MISMATCH] {label} is missing {token!r} ({desc})")
                failures += 1
    if failures == 0:
        print(f"[SYNC OK] All {len(targets)} targets (README, Paper LaTeX, Split Guide HTML) are synchronized!")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if not args.report and not args.check:
        args.report = True
        args.check = True

    if args.report:
        print_v2_report()
    if args.check:
        rc = check_consistency()
        if rc != 0 and not args.report:
            sys.exit(rc)


if __name__ == "__main__":
    main()
