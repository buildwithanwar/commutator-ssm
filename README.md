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
│   ├── benchmark_triton_speed.py        # Stage 2: 4-Model Pure-SRAM Triton tok/s & Peak HBM profiler (Table 3)
│   ├── train_fineweb_scale.py           # Stage 3: 125M (1 GPU) & 350M (torchrun DDP) FineWeb-Edu pretrainer
│   └── modal_cloud_runner.py            # Zero-SSH serverless A100 cloud runner ($30/mo FREE Modal credits)
├── tests/
│   └── test_numerics_and_scans.py       # 6/6 CPU + GPU Triton + PD-SSM + Cotangent-Backward + BF16 Autocast pytest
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

### Other Free & Cheap Cloud Options
1. **Modal Free A100 (\$30/month free credits):** `modal run scripts/modal_cloud_runner.py --stage triton-bench`
2. **Solo Open-Source Grants:** `Modal for Academics`, `Prime Intellect`, `Nebius`, or `Google Cloud Research Credits`.
3. **Fast Overnight `4x H100 80GB` Pod (`~\$95–\$115` on Vast.ai / RunPod):**
   ```bash
   torchrun --standalone --nproc_per_node=4 scripts/train_fineweb_scale.py \
     --preset medium_350m --arch ours --seq-len 2048 --micro-batch 8 --grad-accum 8 --steps 25000 --auto-resume
   ```
