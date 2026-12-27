# `commutator-ssm`: Commutator-Gated Orthogonal Edge-Memory SSM (Project 1 — Research-Ready Repo)

Complete, `BF16`-verified PyTorch + Triton research repository for **Project 1 (`C3 v3`)**:
> *"Decoupling Dissipative Context from Orthogonal State-Tracking in Linear RNNs via Pure-Curvature Commutator Gating"*
> **Target Venues:** ICLR / NeurIPS / ICML (Architecture & Theory Track)
> **Target Career Doors:** Google DeepMind Research Engineer (RE) · Anthropic / OpenAI / xAI Member of Technical Staff (MTS)

---

## 1. Repository Layout

```text
p1_commutator_edge_ssm/
├── pyproject.toml                       # Clean `pip install -e .[gpu,dev]` packaging
├── requirements.txt                     # Minimal dependencies (torch, triton, datasets, transformers, pytest)
├── src/commutator_ssm/
│   ├── reference_numpy.py               # Bit-exact BF16 simulator, 9-matmul MatmulExpSO, & Lie-adjoint verifier
│   ├── triton_scan.py                   # Pure-SRAM @triton.jit C=64 SO(8) scan + reverse-cumsum cotangent backward
│   ├── pytorch_module.py                # Bulk + Commutator-Edge blocks, Rank-1 Collinear Carrier, & deadzone gates
│   ├── baselines.py                     # SRAM @triton.jit Mamba-2, Gated DeltaNet, DeltaProduct, & PD-SSM (NeurIPS'25)
│   └── tasks.py                         # Real WikiText-2 train/val + S5 variable-swap & false-alarm OOD generator
├── scripts/
│   ├── run_48h_kill_test.py             # Stage 1a: Single-seed 5-model Real-WikiText Kill-or-Keep gate
│   ├── run_multiseed_and_ablations.py   # Stage 1b: 3-Seed 6-Model Table 1 (incl. PD-SSM) + 5-Row Table 4 Ablations
│   ├── run_hybrid_edge_ablation.py      # v2 Hybrid-Edge Stride Ablation (1/2/3/4 stride + 24L 350M wall-clock ratios)
│   ├── benchmark_triton_speed.py        # Stage 2/v2: Pure-SRAM Triton tok/s, HBM, & 24L 350M Hybrid-LM profiler
│   ├── train_fineweb_scale.py           # Stage 3/v2: 125M & 350M Hybrid-Edge (--edge-stride 3|4) FineWeb-Edu trainer
│   ├── eval_ruler_and_lmeval.py         # v2 Downstream Eval: 4-task RULER (L=2K..16K) + EleutherAI lm-eval harness
│   ├── run_v2_350m_fineweb.sh           # Turnkey v2 350M (medium_350m_hybrid4 vs. Mamba-2) + RULER + lm-eval pipeline
│   ├── run_v2_ruler_lmeval.sh           # Standalone paired RULER (L=2K..16K) + 7-task lm-eval comparison launcher
│   ├── run_v2_a100_h100_bench.sh        # Turnkey v2 A100/H100 Table 3 (d=768 & d=1024 up to L=32K) speed profiler
│   ├── sync_v2_results.py               # Single-source-of-truth JSON auditor syncing README, Paper, & Split Guide
│   └── modal_cloud_runner.py            # Zero-SSH serverless A100/H100 cloud runner ($30/mo FREE Modal credits)
├── tests/
│   └── test_numerics_and_scans.py       # 7/7 CPU + GPU Triton + Hybrid-Edge + Grad-Ckpt + BF16 Autocast pytest
└── paper/
    └── iclr_manuscript_skeleton.tex     # Jargon-free ICLR/NeurIPS LaTeX manuscript synced with Tables 1, 2(4), & 3
```

---

## 2. Live Verified Results (`BF16` + `Triton 3.6.0`)

![Figure 1: Zero-Shot OOD S5 Tracking & 125M FineWeb-Edu Scale](paper/figures/fig1_ood_and_125m_scale.png)

Your persistent WSL2 Ubuntu environment is installed and ready at `/root/.venvs/p1_rtx5070`:
```bash
source /root/.venvs/p1_rtx5070/bin/activate
cd /mnt/c/Users/anwar/.gemini/antigravity/scratch/hepth_ai_research/p1_commutator_edge_ssm
pytest -v
python scripts/run_multiseed_and_ablations.py --steps 2500 --batch-size 16 --seeds 42,43,44
python scripts/benchmark_triton_speed.py
```

### A. Table 1 — 3-Seed (`42, 43, 44`) 6-Model Held-Out `WikiText-2` Validation + Zero-Shot $S_5$ OOD (`results/table1_multiseed_batch16_20m.json`)
- **`Commutator-Edge-SSM (Ours, 5.58M)`:** **`100.00% ± 0.00%`** ($1\times$, `3/3` seeds!) $\to$ **`99.94% ± 0.08%`** ($2\times$) $\to$ **`99.61% ± 0.42%`** ($4\times$) $\to$ **`91.28% ± 7.31%`** ($8\times$ OOD; `96.51%` on `seed 42`, `96.38%` on `seed 44`) $\to$ **`72.39% ± 13.65%`** ($16\times$ OOD at `L = 8,192`; reaching **`87.17%`** on `seed 44`!) | **Held-Out `WikiText-2` Val PPL:** **`208.57 ± 5.79`** (`203.64` on `seed 42`, within `2.9%` of `Mamba-2`!)
- **`Mamba-2 (5.32M, ICML'24)`:** `19.16% ± 0.74%` ($1\times$) $\to$ `22.77% ± 0.85%` ($8\times$) $\to$ `20.16% ± 0.45%` ($16\times$) | `Val PPL: 202.74 ± 2.54` (`0/3` seeds escape $\mathsf{TC}^0$)
- **`Gated DeltaNet (n_h=1, 5.32M, ICLR'25)`:** `73.68% ± 37.22%` ($1\times$, bimodal `1/3` seed saddle failure!) $\to$ `59.51% ± 27.61%` ($8\times$) $\to$ `42.61% ± 16.82%` ($16\times$) | `Val PPL: 207.39 ± 6.70`
- **`DeltaProduct (n_h=4, 6.91M, NeurIPS'25)`:** `29.84% ± 1.18%` ($1\times$) $\to$ `20.76% ± 0.28%` ($8\times$) $\to$ `20.19% ± 0.47%` ($16\times$) | `Val PPL: 206.71 ± 9.68` *(and `99.66% -> 61.07%` at $8\times \to 24.71\%$ at $16\times$ on its escaping sequential-RNG init)*
- **`PD-SSM (5.48M, IBM, NeurIPS'25)`:** `18.57% ± 0.00%` ($1\times$) $\to$ `23.62% ± 0.00%` ($8\times$) $\to$ `19.82% ± 0.00%` ($16\times$) | `Val PPL: 275.06 ± 7.42`
- **`Direct Lie-SO(8) w/o Commutator + Identical Deadzone Gate (5.58M, Sung/Jia'26)`:** `20.05% ± 1.08%` ($1\times$) $\to$ `20.04% ± 1.30%` ($8\times$) $\to$ `20.21% ± 0.51%` ($16\times$) | `Val PPL: 205.38 ± 3.01` (`0/3` seeds escape even with identical sparse deadzone write/read gating!)

### B. Table 2 — `125M` Real `FineWeb-Edu` Language Modeling Scale Validation (`results/table2_small_125m_summary.json`)
Trained head-to-head in native `BF16` on streamed `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `1,500` steps = `196.6M` tokens, `L = 2,048`, `12L, d = 768`, `vocab = 50,304`, first `2,500` docs strictly held out for validation):
- **`Commutator-Edge-SSM (Ours, 128.06M, +3.53% params)`:** **`80.53` Held-Out `FineWeb-Edu` Val PPL (`-1.80` PPL / `-2.19%` better than `Mamba-2`!)** | `85.62` Train PPL | `17.68 GB` Peak VRAM | `11.42 h` (`41,105.9 s`)
- **`Mamba-2 (Bulk Only, 123.70M)`:** `82.33` Held-Out `FineWeb-Edu` Val PPL | `87.16` Train PPL | `14.71 GB` Peak VRAM | `5.57 h` (`20,065.8 s`)

### C. Table 4 — Surgical 5-Row Component Ablation (`20.5M` Tokens, `seed=42`, `results/table4_ablations_20m_seed42.json`)
- **Full `Commutator-Edge-SSM (M=4)`:** `100.00%` ($1\times$) | `100.00%` ($2\times$) | `99.91%` ($4\times$) | **`96.51%` ($8\times$ OOD)** | **`75.76%` ($16\times$ OOD)** | **`Val PPL: 203.64`**
- **$-$ Multi-Slot `vMF` Routing ($M=1$ Single Slot):** `90.74%` at $8\times$ (**`-5.77 pp`**) | `68.84%` at $16\times$ (**`-6.92 pp`**) | `Val PPL: 206.09` *(and **`-28.59 pp`** under the `10.2M` half-token budget)*
- **$-$ Rank-1 Collinear Carrier ($X_0=0$, Theorem 1 vs. Jia'26 Saddle):** `55.44%` at $8\times$ (**`-41.07 pp`**) | `33.20%` at $16\times$ (**`-42.56 pp`**) | `Val PPL: 209.11`
- **$+$ Additive Edge Injection ($b_t \neq 0$, Howe'26 Parasitic Pathway Test):** Fits `98.13%` in-distribution at $1\times$, then implodes to **`37.58%`** at $8\times$ (**`-58.93 pp`**) and **`23.35%`** at $16\times$ (**`-52.41 pp`**) with **`317.58` Val PPL (`+113.9` worse)**!
- **$-$ Commutator Gate (`Sung/Jia'26` 1st-Order `Lie-SO(8)`):** **`19.08%`** ($1\times$) | **`19.06%`** ($8\times$, **`-77.45 pp`**) | **`20.91%`** ($16\times$, **`-54.85 pp`**)

### D. Table 3 — Pure-SRAM `@triton.jit` Throughput & Flat Checkpointed HBM (`d=768, M=8`, `results/table3_triton_speed.json`)
- At `L = 8,192`: **`Commutator-Edge-SSM` runs `16.3%` faster than `DeltaProduct` (`51,426` vs. `44,211 tok/s`)** while holding peak activation HBM completely flat at **`1,035.3 -> 1,030.6 MB`** across `L = 1,024 -> 8,192`!

### E. v2 Hybrid-Edge Placement (`edge_layer_stride`) — `1.22x` Wall-Clock & Strict Mamba-2 Parameter Parity (`results/hybrid_edge_stride_ablation.json`)
Placing zero-decay $SO(8)$ `CommutatorEdgeBranch` modules every `edge_layer_stride = S` blocks (end-aligned `(i + 1) % S == 0`) eliminates redundant edge scans while preserving long-horizon $\mathsf{NC}^1$ tracking:
- **Trained `20.5M`-Token Stride Ablation (`4L, d=256, seed=42`, RTX 5070 `BF16`):**
  * **Full-Edge (`stride=1`, `4/4` edge layers, `5.58M`):** `100.0%` ($1\times$) | `99.91%` ($4\times$) | **`96.51%`** ($8\times$ OOD) | `75.76%` ($16\times$) | `203.64` Val PPL | `2.01x` GPU step time (`154.8 ms`)
  * **Hybrid-Edge (`stride=2`, `2/4` edge layers `[1,3]`, `5.45M`):** `100.0%` ($1\times$) | `96.59%` ($4\times$) | `76.51%` ($8\times$) | `51.60%` ($16\times$) | `204.08` Val PPL | `1.41x` GPU step time (`108.5 ms`)
  * **Hybrid-Edge (`stride=3`, `1/4` mid-layer `[2]`, `5.38M`):** `100.0%` ($1\times$) | `95.78%` ($4\times$) | `74.77%` ($8\times$) | `45.62%` ($16\times$) | `208.93` Val PPL | `1.18x` GPU step time (`90.5 ms`)
  * **Hybrid-Edge (`stride=4`, `1/4` top-layer `[3]`, `5.38M`, `+1.2%` params):** **`100.0%`** ($1\times$) | **`97.84%`** ($4\times$) | **`91.68%` ($8\times$ OOD!)** | `52.82%` ($16\times$) | **`204.84` Val PPL** | **`1.23x` GPU step time (`94.7 ms` vs. `Mamba-2` `77.0 ms`)** — confirming end-aligned top-block readout gains **`+16.91 pp`** at $8\times$ OOD over mid-stack placement!
- **24-Layer `medium_350m` (`d=1024`) End-to-End Hardware Profile (RTX 5070 `BF16`):**
  * **`Mamba-2` (`0/24` edge):** `355.52M` params | `1.00x` wall-clock (`2,347 tok/s`)
  * **`Full-Edge` (`stride=1`, `24/24` edge):** `367.15M` (`+3.27%`) | `2.03x` wall-clock (`1,154 tok/s`)
  * **`Hybrid-Edge` (`stride=3`, `8/24` edge):** `359.40M` (`+1.09%`) | **`1.38x`** wall-clock (`1,705 tok/s`)
  * **`Hybrid-Edge` (`stride=4`, `6/24` edge, `--match-mamba2-params`, `mlp_hidden=2688`):** **`353.71M` (`-0.51%`, strictly $\le$ `Mamba-2`!)** | **`1.22x` wall-clock (`1,929 tok/s`)**!

---

## 3. One-Command Google Cloud (`\$300` Credit) & Cloud GPU Execution

Open **Google Cloud Console** in any browser, click the top-right **`>_` (Activate Cloud Shell)** icon, and paste:

```bash
# 1. In GCP Browser Cloud Shell (creates a 70%-discounted Spot NVIDIA L4 24GB GPU VM):
git clone https://github.com/<YOUR_GITHUB_USERNAME>/commutator-ssm.git
cd commutator-ssm
bash scripts/gcp_cloudshell_create_vm.sh            # Use `--gpus 4` for 4x L4 DDP, or `--a100` for A100

# 2. Wait ~60s, SSH into the GPU VM, and run matched Mamba-2 vs. Ours on streamed FineWeb-Edu (auto-shuts down when done!):
gcloud compute ssh commutator-ssm-gpu --zone=us-central1-a
tmux new -s train
git clone https://github.com/<YOUR_GITHUB_USERNAME>/commutator-ssm.git && cd commutator-ssm
bash scripts/run_table2_on_gpu_vm.sh --preset small_125m --steps 5000 --shutdown
```

### v2 Ready-to-Run `350M` Hybrid-Edge (`medium_350m_hybrid4`), `RULER` / `lm-eval`, & `A100/H100` Benchmarks
1. **Turnkey `350M` `FineWeb-Edu` (`medium_350m_hybrid4` vs. `Mamba-2 350M`) + Paired `RULER` + `lm-eval` (`4x H100 / A100`):**
   ```bash
   # Auto-detects GPUs/VRAM, trains matched Mamba-2 (355.52M) vs. medium_350m_hybrid4 (353.71M, 6/24 SO(8) layers, ~1.22x wall-clock),
   # runs paired RULER (L=2K..16K) + 7-task lm-eval, and writes table2_v2_medium_350m_summary.json + eval_v2_medium_350m_comparison.json:
   bash scripts/run_v2_350m_fineweb.sh --steps 10000 --shutdown
   ```
2. **Standalone Paired `RULER` (`L=2048..16384`) + EleutherAI `lm-eval` (`medium_350m_hybrid4` vs. `Mamba-2 350M`):**
   ```bash
   bash scripts/run_v2_ruler_lmeval.sh \
     --ours-ckpt checkpoints/medium_350m_ours_s4_matched_latest.pt \
     --mamba-ckpt checkpoints/medium_350m_mamba2_latest.pt \
     --ruler-lengths 2048,4096,8192,16384 --ruler-samples 25
   ```
3. **Official `A100 / H100` Table 3 Kernel + 24L `350M` Speed Profiler (`L=1K..32K`):**
   ```bash
   bash scripts/run_v2_a100_h100_bench.sh
   # Or zero-SSH via Modal ($30/mo free credits):
   modal run scripts/modal_cloud_runner.py --stage triton-bench-v2 --gpu H100
   ```
4. **Verify Cross-Document Consistency (`README.md` + `paper/` + `Split Guide`):**
   ```bash
   python scripts/sync_v2_results.py --report --check
   ```
