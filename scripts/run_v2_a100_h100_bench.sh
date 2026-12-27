#!/usr/bin/env bash
# ==============================================================================
# v2 A100 / H100 Table 3 Pure-SRAM Triton & 24L 350M Hybrid-Edge Speed Profiler
# Profiles:
#   1. Single-Block Kernel Table at d=768 (125M width, L=1024..32768)
#   2. Single-Block Kernel Table at d=1024 (350M width, L=1024..32768)
#      + Full 24-Layer 350M End-to-End Hybrid-Edge LM Table (Mamba-2 vs stride=1,2,3,4)
#
# Usage:
#   bash scripts/run_v2_a100_h100_bench.sh
# ==============================================================================
set -euo pipefail

ITERS=20
TOKENS_PER_BATCH=16384
LENGTHS="1024,2048,4096,8192,16384,32768"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iters) ITERS="$2"; shift 2 ;;
    --tokens-per-batch) TOKENS_PER_BATCH="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

nvidia-smi
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"

if [[ -d ".venv_gpu" ]]; then
  source .venv_gpu/bin/activate
fi

CKPT_FLAG=()
FULL_LM_BATCH=4
if [[ "${VRAM_MB}" -lt 35000 ]]; then
  CKPT_FLAG=(--grad-checkpoint)
  FULL_LM_BATCH=1
  TOKENS_PER_BATCH=8192
  LENGTHS="1024,2048,4096,8192,16384"
fi

echo "=== [1/2] Benchmarking d=768 (125M Block) across L=${LENGTHS} ==="
python scripts/benchmark_triton_speed.py \
  --preset small_125m \
  --lengths "${LENGTHS}" \
  --tokens-per-batch "${TOKENS_PER_BATCH}" \
  --iters "${ITERS}" \
  --out results/table3_v2_d768_speed.json

echo "=== [2/2] Benchmarking d=1024 (350M Block + Full 24L Hybrid-Edge LM Ratios) across L=${LENGTHS} ==="
python scripts/benchmark_triton_speed.py \
  --preset medium_350m \
  --lengths "${LENGTHS}" \
  --tokens-per-batch "${TOKENS_PER_BATCH}" \
  --iters "${ITERS}" \
  --include-full-lm \
  --full-lm-seq-len 2048 \
  --full-lm-batch "${FULL_LM_BATCH}" \
  "${CKPT_FLAG[@]}" \
  --out results/table3_v2_d1024_350m_speed.json

echo "=== Completed v2 A100/H100 Table 3 Profiling! ==="
python scripts/sync_v2_results.py --report
