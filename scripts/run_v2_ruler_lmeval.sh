#!/usr/bin/env bash
# ==============================================================================
# Standalone Head-to-Head RULER (L=2K..16K) + EleutherAI `lm-eval` Runner
# Compares `medium_350m_hybrid4` vs. `Mamba-2 (350M)` Checkpoints on Identical Prompts
#
# Usage:
#   # Run full RULER (2048..16384) + 7-task zero-shot lm-eval on saved 350M checkpoints:
#   bash scripts/run_v2_ruler_lmeval.sh
#
#   # Custom checkpoint paths or RULER-only fast check:
#   bash scripts/run_v2_ruler_lmeval.sh \
#     --ours-ckpt checkpoints/medium_350m_ours_s4_matched_latest.pt \
#     --mamba-ckpt checkpoints/medium_350m_mamba2_latest.pt \
#     --ruler-lengths 2048,4096,8192,16384 --ruler-samples 50
# ==============================================================================
set -euo pipefail

OURS_CKPT=""
MAMBA_CKPT=""
RULER_LENGTHS="2048,4096,8192,16384"
RULER_SAMPLES=25
LMEVAL_TASKS="lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,boolq"
LMEVAL_LIMIT=0
RUN_LMEVAL=1
OUT_JSON="results/eval_v2_medium_350m_comparison.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ours-ckpt) OURS_CKPT="$2"; shift 2 ;;
    --mamba-ckpt) MAMBA_CKPT="$2"; shift 2 ;;
    --ruler-lengths) RULER_LENGTHS="$2"; shift 2 ;;
    --ruler-samples) RULER_SAMPLES="$2"; shift 2 ;;
    --lmeval-tasks) LMEVAL_TASKS="$2"; shift 2 ;;
    --lmeval-limit) LMEVAL_LIMIT="$2"; shift 2 ;;
    --skip-lmeval) RUN_LMEVAL=0; shift ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -d ".venv_gpu" ]]; then
  source .venv_gpu/bin/activate
fi

# Auto-locate medium_350m_hybrid4 & Mamba-2 checkpoints (preferring compact 710MB _weights_bf16.pt when present!)
if [[ -z "${OURS_CKPT}" ]]; then
  for CAND in \
    "checkpoints/medium_350m_ours_s4_matched_weights_bf16.pt" \
    "checkpoints/medium_350m_ours_s4_matched_latest.pt" \
    "checkpoints/medium_350m_ours_s4_weights_bf16.pt" \
    "checkpoints/medium_350m_ours_s4_latest.pt"; do
    if [[ -f "${CAND}" ]]; then
      OURS_CKPT="${CAND}"
      break
    fi
  done
  if [[ -z "${OURS_CKPT}" ]]; then
    echo "ERROR: Could not find medium_350m_ours_s4 checkpoint in checkpoints/; pass --ours-ckpt <path>"
    exit 1
  fi
fi

if [[ -z "${MAMBA_CKPT}" ]]; then
  if [[ -f "checkpoints/medium_350m_mamba2_weights_bf16.pt" ]]; then
    MAMBA_CKPT="checkpoints/medium_350m_mamba2_weights_bf16.pt"
  else
    MAMBA_CKPT="checkpoints/medium_350m_mamba2_latest.pt"
  fi
fi

if [[ "${RUN_LMEVAL}" -eq 1 ]]; then
  python -c "import lm_eval" 2>/dev/null || pip install -q lm-eval
fi

LMEVAL_ARGS=()
if [[ "${RUN_LMEVAL}" -eq 1 ]]; then
  LMEVAL_ARGS=(--run-lmeval --lmeval-tasks "${LMEVAL_TASKS}" --lmeval-limit "${LMEVAL_LIMIT}")
fi

COMPARE_ARGS=()
if [[ -f "${MAMBA_CKPT}" ]]; then
  COMPARE_ARGS=(--compare-checkpoint "${MAMBA_CKPT}")
  echo "=== Paired Evaluation: ${OURS_CKPT} vs. ${MAMBA_CKPT} ==="
else
  echo "=== Single Checkpoint Evaluation: ${OURS_CKPT} (Mamba-2 ckpt ${MAMBA_CKPT} not found) ==="
fi

python scripts/eval_ruler_and_lmeval.py \
  --checkpoint "${OURS_CKPT}" \
  "${COMPARE_ARGS[@]}" \
  --run-ruler \
  --ruler-lengths "${RULER_LENGTHS}" \
  --ruler-samples "${RULER_SAMPLES}" \
  "${LMEVAL_ARGS[@]}" \
  --out "${OUT_JSON}"

echo "=== Saved RULER + lm-eval results to ${OUT_JSON} ==="
