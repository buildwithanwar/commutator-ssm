#!/usr/bin/env bash
# ==============================================================================
# Turnkey Table-2 FineWeb-Edu Runner (Runs on ANY Linux GPU VM: GCP / Modal / RunPod / Vast)
# Automatically:
#   1. Installs venv + PyTorch/Triton dependencies & runs 6/6 pytest check
#   2. Detects 1..8 GPUs and runs matched Mamba-2 vs. Commutator-Edge-SSM on FineWeb-Edu
#   3. Saves results/table2_summary.json (+ auto-resumes if a Spot VM ever restarts!)
#   4. Optionally powers off the VM (--shutdown) 2 minutes after completion so $0 idle burn!
#
# Usage (inside tmux on the GPU VM):
#   bash scripts/run_table2_on_gpu_vm.sh --preset small_125m --steps 5000 --shutdown
#   bash scripts/run_table2_on_gpu_vm.sh --preset medium_350m --steps 10000 --shutdown
# ==============================================================================
set -euo pipefail

PRESET="small_125m"
STEPS=5000
MICRO_BATCH=4
SEQ_LEN=2048
EDGE_STRIDE=1
GRAD_CKPT=0
AUTO_SHUTDOWN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --micro-batch) MICRO_BATCH="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --edge-stride) EDGE_STRIDE="$2"; shift 2 ;;
    --grad-checkpoint) GRAD_CKPT=1; shift ;;
    --shutdown) AUTO_SHUTDOWN=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "=== [1/4] Checking NVIDIA GPUs & Setting Up Python Environment ==="
nvidia-smi
NGPUS="$(nvidia-smi -L | wc -l)"
echo "Detected ${NGPUS} GPU(s)."

if [[ ! -d ".venv_gpu" ]]; then
  python3 -m venv .venv_gpu --system-site-packages
fi
source .venv_gpu/bin/activate
python -c "import torch" 2>/dev/null || pip install --upgrade pip torch --index-url https://download.pytorch.org/whl/cu124
pip install -q triton datasets transformers tqdm pytest
pip install -q -e . --no-deps

echo "=== [2/4] Running 6/6 Mathematical + Triton GPU Verification Suite ==="
pytest -v

# Keep global batch = 64 sequences * 2048 tokens = 131,072 tok/step (or 262,144 on 4+ GPUs)
GRAD_ACCUM=$(( 16 / NGPUS ))
if [[ "${GRAD_ACCUM}" -lt 2 ]]; then
  GRAD_ACCUM=2
fi

if [[ "${NGPUS}" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="${NGPUS}")
else
  LAUNCHER=(python)
fi

echo "=== [3/4] Running Matched FineWeb-Edu Pretraining (${PRESET}, steps=${STEPS}, stride=${EDGE_STRIDE}, NGPUS=${NGPUS}, accum=${GRAD_ACCUM}) ==="
CKPT_ARGS=()
if [[ "${GRAD_CKPT}" -eq 1 ]]; then
  CKPT_ARGS=(--grad-checkpoint)
fi
for ARCH in mamba2 ours; do
  if [[ "${ARCH}" == "ours" && "${EDGE_STRIDE}" -gt 1 ]]; then
    OUT_JSON="results/table2_${PRESET}_ours_s${EDGE_STRIDE}.json"
    STRIDE_ARGS=(--edge-stride "${EDGE_STRIDE}")
  else
    OUT_JSON="results/table2_${PRESET}_${ARCH}.json"
    STRIDE_ARGS=()
  fi
  if [[ -f "${OUT_JSON}" ]]; then
    echo "Skipping already-completed ${OUT_JSON}"
    continue
  fi
  "${LAUNCHER[@]}" scripts/train_fineweb_scale.py \
    --preset "${PRESET}" \
    --arch "${ARCH}" \
    "${STRIDE_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    --seq-len "${SEQ_LEN}" \
    --micro-batch "${MICRO_BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --steps "${STEPS}" \
    --auto-resume \
    --out-json "${OUT_JSON}"
done

echo "=== [4/4] Compiling Final Table 2 Summary JSON ==="
python - << PY
import glob, json
rows = [json.load(open(p)) for p in sorted(glob.glob("results/table2_${PRESET}_*.json"))]
with open("results/table2_${PRESET}_summary.json", "w") as f:
    json.dump(rows, f, indent=2)
print(json.dumps(rows, indent=2))
PY

if [[ "${AUTO_SHUTDOWN}" -eq 1 ]]; then
  echo "Training complete! Scheduling clean VM shutdown in 2 minutes to save 100% of remaining GPU credits..."
  echo "(Download results/table2_${PRESET}_summary.json anytime by starting the VM or via gcloud compute scp!)"
  sudo shutdown -h +2
fi
