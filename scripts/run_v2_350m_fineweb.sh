#!/usr/bin/env bash
# ==============================================================================
# v2 Turnkey 350M FineWeb-Edu Runner (`medium_350m_hybrid4` vs. `Mamba-2 350M`)
# + Automated Paired RULER (`L=2048..16384`) & EleutherAI `lm-eval` Zero-Shot Suite
#
# Runs on ANY Linux Multi-GPU / Single-GPU Pod (4x H100 / 4x A100 / 4x L4 / RunPod / Vast / GCP):
#   1. Sets up `.venv_gpu` (incl. `lm-eval`) & verifies `7/7` pytest suite
#   2. Auto-detects GPU count & VRAM (auto-enabling `--grad-checkpoint` if VRAM < 45 GB)
#      while locking global batch = `GLOBAL_SEQS * SEQ_LEN` tokens/step identically across models
#   3. Trains matched `Mamba-2 (355.52M)` and `medium_350m_hybrid4 (353.71M param-matched, 6/24 SO(8) layers, ~1.22x wall-clock)`
#      head-to-head on streamed `HuggingFaceFW/fineweb-edu` (`sample-10BT`) with `--auto-resume`
#   4. Runs paired RULER (`L=2048..16384`) + 7-task `lm-eval` via `scripts/run_v2_ruler_lmeval.sh`
#   5. Compiles `results/table2_v2_medium_350m_summary.json` & `results/eval_v2_medium_350m_comparison.json`
#
# Usage (inside tmux):
#   bash scripts/run_v2_350m_fineweb.sh --steps 10000 --shutdown
#   bash scripts/run_v2_350m_fineweb.sh --steps 20000 --no-match-params
# ==============================================================================
set -euo pipefail

PRESET="medium_350m_hybrid4"
EDGE_STRIDE=4
STEPS=10000
SEQ_LEN=2048
GLOBAL_SEQS=128       # 128 * 2048 = 262,144 tokens/step (10k steps = 2.62B tokens; 20k = 5.24B tokens)
MICRO_BATCH=0         # 0 = auto-select based on per-GPU VRAM
LR="3e-4"
EVAL_EVERY=500
SAVE_EVERY=200
MATCH_PARAMS=1        # Default ON: 353.71M (mlp_hidden=2688, 64-aligned) <= Mamba-2 355.52M at 1.22x wall-clock!
FORCE_GRAD_CKPT=0
RUN_LMEVAL=1
RULER_SAMPLES=25
AUTO_SHUTDOWN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --edge-stride) EDGE_STRIDE="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --global-seqs) GLOBAL_SEQS="$2"; shift 2 ;;
    --micro-batch) MICRO_BATCH="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --eval-every) EVAL_EVERY="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --grad-checkpoint|--grad-checkpointing) FORCE_GRAD_CKPT=1; shift ;;
    --match-mamba2-params) MATCH_PARAMS=1; shift ;;
    --no-match-params) MATCH_PARAMS=0; shift ;;
    --ruler-samples) RULER_SAMPLES="$2"; shift 2 ;;
    --skip-lmeval) RUN_LMEVAL=0; shift ;;
    --shutdown) AUTO_SHUTDOWN=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ "${PRESET}" == "medium_350m_hybrid3" && "${EDGE_STRIDE}" -eq 4 ]]; then
  EDGE_STRIDE=3
fi
if [[ "${PRESET}" == medium_350m* ]]; then
  BASE_PRESET="medium_350m"
else
  BASE_PRESET="${PRESET}"
fi

echo "=== [1/5] Checking NVIDIA GPUs & Preparing Python Environment ==="
nvidia-smi
NGPUS="$(nvidia-smi -L | wc -l)"
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
echo "Detected ${NGPUS} GPU(s), ${VRAM_MB} MB VRAM per GPU."

if [[ ! -d ".venv_gpu" ]]; then
  python3 -m venv .venv_gpu --system-site-packages
fi
source .venv_gpu/bin/activate
python -c "import torch" 2>/dev/null || pip install --upgrade pip torch --index-url https://download.pytorch.org/whl/cu124
pip install -q triton datasets transformers tqdm pytest
if [[ "${RUN_LMEVAL}" -eq 1 ]]; then
  python -c "import lm_eval" 2>/dev/null || pip install -q lm-eval
fi
pip install -q -e . --no-deps

echo "=== [2/5] Running 7/7 Mathematical + Triton + Hybrid-Edge Verification Suite ==="
pytest -v

CKPT_FLAG=()
if [[ "${VRAM_MB}" -lt 45000 || "${FORCE_GRAD_CKPT}" -eq 1 ]]; then
  CKPT_FLAG=(--grad-checkpoint)
  if [[ "${MICRO_BATCH}" -eq 0 ]]; then
    MICRO_BATCH=2
  fi
else
  if [[ "${MICRO_BATCH}" -eq 0 ]]; then
    MICRO_BATCH=8
  fi
fi

GRAD_ACCUM=$(( GLOBAL_SEQS / (NGPUS * MICRO_BATCH) ))
if [[ "${GRAD_ACCUM}" -lt 1 ]]; then
  GRAD_ACCUM=1
fi
EFFECTIVE_TOK_PER_STEP=$(( NGPUS * MICRO_BATCH * GRAD_ACCUM * SEQ_LEN ))
echo "Batch config: NGPUS=${NGPUS}, MICRO_BATCH=${MICRO_BATCH}, GRAD_ACCUM=${GRAD_ACCUM}, TOK/STEP=${EFFECTIVE_TOK_PER_STEP}, CKPT=${CKPT_FLAG[*]:-none}"

if [[ "${NGPUS}" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="${NGPUS}")
else
  LAUNCHER=(python)
fi

OURS_TAG="ours_s${EDGE_STRIDE}"
EXTRA_OURS_FLAGS=(--edge-stride "${EDGE_STRIDE}")
if [[ "${MATCH_PARAMS}" -eq 1 ]]; then
  OURS_TAG="${OURS_TAG}_matched"
  EXTRA_OURS_FLAGS+=(--match-mamba2-params)
fi

echo "=== [3/5] Training Matched 350M Mamba-2 vs. ${PRESET} (${OURS_TAG}) on Streamed FineWeb-Edu ==="
OUT_MAMBA="results/table2_v2_${BASE_PRESET}_mamba2.json"
if [[ ! -f "${OUT_MAMBA}" ]]; then
  "${LAUNCHER[@]}" scripts/train_fineweb_scale.py \
    --preset "${PRESET}" \
    --arch mamba2 \
    --seq-len "${SEQ_LEN}" \
    --micro-batch "${MICRO_BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --steps "${STEPS}" \
    --lr "${LR}" \
    --eval-every "${EVAL_EVERY}" \
    --save-every "${SAVE_EVERY}" \
    "${CKPT_FLAG[@]}" \
    --auto-resume \
    --out-json "${OUT_MAMBA}"
fi
# Once Mamba-2 finishes and exports its 777MB *_weights_bf16.pt, free the 4.26GB optimizer state on 60GB GCP disks!
if [[ -f "${OUT_MAMBA}" && -f "checkpoints/${BASE_PRESET}_mamba2_weights_bf16.pt" ]]; then
  rm -f "checkpoints/${BASE_PRESET}_mamba2_latest.pt"
fi

OUT_OURS="results/table2_v2_${BASE_PRESET}_${OURS_TAG}.json"
if [[ ! -f "${OUT_OURS}" ]]; then
  "${LAUNCHER[@]}" scripts/train_fineweb_scale.py \
    --preset "${PRESET}" \
    --arch ours \
    "${EXTRA_OURS_FLAGS[@]}" \
    --seq-len "${SEQ_LEN}" \
    --micro-batch "${MICRO_BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --steps "${STEPS}" \
    --lr "${LR}" \
    --eval-every "${EVAL_EVERY}" \
    --save-every "${SAVE_EVERY}" \
    "${CKPT_FLAG[@]}" \
    --auto-resume \
    --out-json "${OUT_OURS}"
fi
if [[ -f "${OUT_OURS}" && -f "checkpoints/${BASE_PRESET}_${OURS_TAG}_weights_bf16.pt" ]]; then
  rm -f "checkpoints/${BASE_PRESET}_${OURS_TAG}_latest.pt"
fi

echo "=== [4/5] Running Paired Head-to-Head RULER (L=2048..16384) & lm-eval Zero-Shot Suite ==="
MAMBA_CKPT="checkpoints/${BASE_PRESET}_mamba2_weights_bf16.pt"
if [[ ! -f "${MAMBA_CKPT}" ]]; then
  MAMBA_CKPT="checkpoints/${BASE_PRESET}_mamba2_latest.pt"
fi
OURS_CKPT="checkpoints/${BASE_PRESET}_${OURS_TAG}_weights_bf16.pt"
if [[ ! -f "${OURS_CKPT}" ]]; then
  OURS_CKPT="checkpoints/${BASE_PRESET}_${OURS_TAG}_latest.pt"
fi
COMPARE_OUT="results/eval_v2_${BASE_PRESET}_comparison.json"

RULER_SCRIPT_ARGS=(
  --ours-ckpt "${OURS_CKPT}"
  --mamba-ckpt "${MAMBA_CKPT}"
  --ruler-lengths "2048,4096,8192,16384"
  --ruler-samples "${RULER_SAMPLES}"
  --out "${COMPARE_OUT}"
)
if [[ "${RUN_LMEVAL}" -eq 0 ]]; then
  RULER_SCRIPT_ARGS+=(--skip-lmeval)
fi
bash scripts/run_v2_ruler_lmeval.sh "${RULER_SCRIPT_ARGS[@]}"

echo "=== [5/5] Compiling Unified Table 2 v2 Summary & Checking Manuscript Sync ==="
python - << PY
import json, os
paths = ["${OUT_MAMBA}", "${OUT_OURS}"]
rows = [json.load(open(p)) for p in paths if os.path.exists(p)]
if len(rows) == 2 and rows[0].get("wall_sec", 0) > 0:
    m_wall = rows[0]["wall_sec"]
    m_ppl = rows[0]["heldout_fineweb_val_ppl"]
    for r in rows:
        r["wall_ratio_vs_mamba2"] = round(r["wall_sec"] / m_wall, 3)
        r["val_ppl_delta_vs_mamba2"] = round(r["heldout_fineweb_val_ppl"] - m_ppl, 2)
summary_path = "results/table2_v2_${BASE_PRESET}_summary.json"
with open(summary_path, "w") as f:
    json.dump(rows, f, indent=2)
print("Saved", summary_path)
print(json.dumps(rows, indent=2))
PY

python scripts/sync_v2_results.py --report

if [[ "${AUTO_SHUTDOWN}" -eq 1 ]]; then
  echo "All v2 350M FineWeb-Edu + RULER + lm-eval runs finished! Shutting down VM in 2 minutes..."
  sudo shutdown -h +2
fi
