#!/usr/bin/env bash
# ==============================================================================
# One-Command Google Cloud Shell Launcher for Project 1 (Commutator-Edge-SSM)
# Run directly inside GCP Browser Cloud Shell (>_ icon at top right):
#   bash scripts/gcp_cloudshell_create_vm.sh             # Default: 1x L4 24GB Spot (~$0.28/hr, instant quota!)
#   bash scripts/gcp_cloudshell_create_vm.sh --gpus 4    # Fast DDP: 4x L4 96GB Spot (~$1.12/hr)
#   bash scripts/gcp_cloudshell_create_vm.sh --a100      # 1x A100 40GB Spot (~$1.10/hr, once A100 quota=1)
# ==============================================================================
set -euo pipefail

VM_NAME="commutator-ssm-gpu"
ZONE="${ZONE:-us-central1-a}"
GPUS=1
USE_A100=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --a100) USE_A100=1; shift ;;
    --zone) ZONE="$2"; shift 2 ;;
    --name) VM_NAME="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

PROJECT_ID="$(gcloud config get-value project)"
echo "=== [1/3] Active GCP Project: ${PROJECT_ID} (Zone: ${ZONE}) ==="
echo "Enabling Compute Engine API ($0.00 cost)..."
gcloud services enable compute.googleapis.com --project="${PROJECT_ID}"

if [[ "${USE_A100}" -eq 1 ]]; then
  if [[ "${GPUS}" -eq 1 ]]; then
    MACHINE_TYPE="a2-highgpu-1g"
  elif [[ "${GPUS}" -eq 2 ]]; then
    MACHINE_TYPE="a2-highgpu-2g"
  else
    MACHINE_TYPE="a2-highgpu-4g"
  fi
  echo "=== [2/3] Creating SPOT NVIDIA A100 VM (${MACHINE_TYPE}, ~70% Spot discount) ==="
else
  if [[ "${GPUS}" -eq 1 ]]; then
    MACHINE_TYPE="g2-standard-8"
  elif [[ "${GPUS}" -eq 2 ]]; then
    MACHINE_TYPE="g2-standard-24"
  else
    MACHINE_TYPE="g2-standard-48"
  fi
  echo "=== [2/3] Creating SPOT NVIDIA L4 (24GB/GPU) VM (${MACHINE_TYPE}, ~70% Spot discount) ==="
fi

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-2-7-cu128-ubuntu-2204-nvidia-570 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=60GB \
  --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True" \
  || gcloud compute instances create "${VM_NAME}" \
      --project="${PROJECT_ID}" \
      --zone="${ZONE}" \
      --machine-type="${MACHINE_TYPE}" \
      --provisioning-model=SPOT \
      --instance-termination-action=STOP \
      --maintenance-policy=TERMINATE \
      --image-family=common-cu124-ubuntu-2204-nvidia-550 \
      --image-project=deeplearning-platform-release \
      --boot-disk-size=60GB \
      --boot-disk-type=pd-balanced \
      --metadata="install-nvidia-driver=True"

echo ""
echo "=== [3/3] VM '${VM_NAME}' Created! Wait ~60s for boot, then run ONE command to SSH & train: ==="
echo "gcloud compute ssh ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID}"
