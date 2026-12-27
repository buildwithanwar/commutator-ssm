#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates Publication-Grade 2-Panel Figure 1 directly from verified JSON results:
  - Panel (a): 3-Seed Zero-Shot OOD S_5 State-Tracking under 90% Unseen WikiText-2 Validation
               (results/table1_multiseed_batch16_20m.json, L = 512 -> 8192)
  - Panel (b): 125M-Scale Real FineWeb-Edu Language Modeling Perplexity (L=2048, 196.6M tokens)
               (results/table2_small_125m_summary.json, Mamba-2 vs. Commutator-Edge-SSM)

Outputs:
  paper/figures/fig1_ood_and_125m_scale.pdf  (vector PDF for LaTeX)
  paper/figures/fig1_ood_and_125m_scale.png  (300 DPI PNG for README / visual check)
"""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
T1_PATH = os.path.join(ROOT, "results", "table1_multiseed_batch16_20m.json")
T2_PATH = os.path.join(ROOT, "results", "table2_small_125m_summary.json")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    with open(T1_PATH, encoding="utf-8") as f:
        t1 = json.load(f)["table1_summary"]
    with open(T2_PATH, encoding="utf-8") as f:
        t2_list = json.load(f)
    t2 = {r["arch"]: r for r in t2_list}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 3.95), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # ==================== PANEL (a): 3-Seed OOD S_5 Accuracy ====================
    lengths = [512, 1024, 2048, 4096, 8192]
    x_pos = np.arange(len(lengths))
    x_labels = ["512\n(1× ID)", "1024\n(2× OOD)", "2048\n(4× OOD)", "4096\n(8× OOD)", "8192\n(16× OOD)"]

    specs = [
        ("commutator_edge_ssm", "Commutator-Edge-SSM (Ours)", "#1D4ED8", "-", "o", 2.6, True, 6),
        ("gated_deltanet_nh1", "Gated DeltaNet (ICLR'25)", "#D97706", "--", "s", 1.8, True, 5),
        ("deltaproduct_nh4", "DeltaProduct (NeurIPS'25)", "#DC2626", "-.", "^", 1.7, False, 5),
        ("direct_lie_so8_no_comm", "Direct Lie-SO(8) + Same Gates", "#7C3AED", ":", "D", 1.8, False, 4.5),
        ("pd_ssm_neurips25", "PD-SSM (IBM, NeurIPS'25)", "#0D9488", ":", "v", 1.6, False, 4.5),
        ("mamba2_bulk_only", "Mamba-2 (ICML'24)", "#475569", "--", "x", 1.6, False, 5),
    ]

    ax1.axhline(20.0, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
    ax1.text(4.02, 14.5, "Chance (20%)", fontsize=7.8, color="#64748B", ha="right", style="italic")

    for key, label, color, ls, marker, lw, show_band, ms in specs:
        row = t1[key]
        means = np.array([row[f"acc_L{L}_mean"] for L in lengths])
        stds = np.array([row[f"acc_L{L}_std"] for L in lengths])
        z = 10 if key == "commutator_edge_ssm" else 4
        ax1.plot(x_pos, means, label=label, color=color, linestyle=ls, marker=marker,
                 linewidth=lw, markersize=ms, zorder=z)
        if show_band:
            alpha = 0.16 if key == "commutator_edge_ssm" else 0.11
            ax1.fill_between(x_pos, np.clip(means - stds, 0, 100), np.clip(means + stds, 0, 100),
                             color=color, alpha=alpha, linewidth=0, zorder=z - 1)

    # Annotate key points on Ours curve
    ours = t1["commutator_edge_ssm"]
    ann_offsets = [(2, -14), (0, -14), (0, -14), (0, 10), (-2, 11)]
    for idx, L in enumerate(lengths):
        val = ours[f"acc_L{L}_mean"]
        if idx in (0, 2, 3, 4):
            dx, dy = ann_offsets[idx]
            ax1.annotate(
                f"{val:.1f}%",
                (x_pos[idx], val),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=8.0,
                fontweight="bold",
                color="#1E3A8A",
            )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, fontsize=8.3)
    ax1.set_ylim(8, 108)
    ax1.set_xlim(-0.18, 4.22)
    ax1.set_ylabel("Zero-Shot $S_5$ Accuracy (%)", fontsize=9.3, fontweight="bold")
    ax1.set_title("(a) Zero-Shot OOD Tracking Under 90% Unseen WikiText-2 (3 Seeds)", fontsize=9.6, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.24), fontsize=7.0, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", borderpad=0.38, labelspacing=0.28)

    # ==================== PANEL (b): 125M FineWeb-Edu PPL ====================
    categories = ["Held-Out\nFineWeb-Edu Val PPL", "Final\nTrain PPL"]
    m2_vals = [t2["mamba2"]["heldout_fineweb_val_ppl"], t2["mamba2"]["final_train_ppl"]]
    ours_vals = [t2["ours"]["heldout_fineweb_val_ppl"], t2["ours"]["final_train_ppl"]]

    bx = np.arange(len(categories))
    width = 0.34
    bars_m2 = ax2.bar(bx - width / 2, m2_vals, width, label="Mamba-2 (123.7M)",
                      color="#64748B", edgecolor="#334155", linewidth=0.7, zorder=3)
    bars_ours = ax2.bar(bx + width / 2, ours_vals, width, label="Ours (128.1M, +3.5%)",
                        color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.7, zorder=3)

    for b in bars_m2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=8.4, color="#334155", fontweight="bold")
    for b in bars_ours:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=8.4, color="#1E3A8A", fontweight="bold")

    diff_val = ours_vals[0] - m2_vals[0]
    ax2.annotate(
        f"{diff_val:.2f} PPL\n(-2.2% lower)",
        xy=(bx[0] + width / 2, ours_vals[0]),
        xytext=(bx[0] + width / 2 + 0.04, 75.8),
        ha="center",
        fontsize=7.9,
        fontweight="bold",
        color="#15803D",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#16A34A", linewidth=0.8),
    )

    ax2.set_xticks(bx)
    ax2.set_xticklabels(categories, fontsize=8.4)
    ax2.set_ylim(72, 91.5)
    ax2.set_ylabel("Perplexity (Lower is Better $\\downarrow$)", fontsize=9.3, fontweight="bold")
    ax2.set_title("(b) 125M Real FineWeb-Edu (L=2048, 196.6M Tok)", fontsize=9.6, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    plt.tight_layout(w_pad=2.0)
    out_pdf = os.path.join(FIG_DIR, "fig1_ood_and_125m_scale.pdf")
    out_png = os.path.join(FIG_DIR, "fig1_ood_and_125m_scale.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_pdf} ({os.path.getsize(out_pdf):,d} bytes)")
    print(f"Saved: {out_png} ({os.path.getsize(out_png):,d} bytes)")


if __name__ == "__main__":
    main()
