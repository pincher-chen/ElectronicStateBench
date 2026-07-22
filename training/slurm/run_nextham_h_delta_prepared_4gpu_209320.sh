#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=${PY:-python}
RUN_DIR="${PROJECT_ROOT}/runs/nextham_h_delta_sidecar_full"
LOG_DIR="${PROJECT_ROOT}/logs"

cd "${PROJECT_ROOT}"
mkdir -p "${RUN_DIR}/checkpoints" "${RUN_DIR}/csv_logs" "${LOG_DIR}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export PYTHONPATH="${PROJECT_ROOT}/training/scripts:${PROJECT_ROOT}/dataset/scripts:${PROJECT_ROOT}/third_party/NextHAM:${PYTHONPATH:-}"

MASTER_PORT="${MASTER_PORT:-29543}"

echo "START_TS=$(date -Is)"
echo "HOST=$(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "MASTER_PORT=${MASTER_PORT}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true
df -h /ssd || true

RESUME_ARG=()
if [[ -f "${RUN_DIR}/checkpoints/latest.pt" ]]; then
  RESUME_ARG=(--resume "${RUN_DIR}/checkpoints/latest.pt")
  echo "RESUME=${RUN_DIR}/checkpoints/latest.pt"
fi

echo "$$" > "${RUN_DIR}/train.pid"

"${PY}" -m torch.distributed.run \
  --nproc_per_node=4 \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT}" \
  training/scripts/train_nextham_sidecar.py \
    --repo-root . \
    --split-dir /path/to/node-local/HCD_processed/full/nextham_h_delta_sidecar_full/splits_size768MiB \
    --graph-root /path/to/node-local/HCD_processed/full/hamgnn_h_graph_fixed \
    --sidecar-root /path/to/node-local/HCD_processed/full/nextham_h_delta_sidecar_full \
    --matrix-root /path/to/node-local/HCD_processed/full/matrix_h_fixed \
    --prepared-cache-root /path/to/node-local/HCD_processed/full/nextham_h_delta_prepared_cache_768MiB \
    --run-dir "${RUN_DIR}" \
    --global-basis-json "${RUN_DIR}/global_basis_768MiB.json" \
    --epochs 70 \
    --max-train-steps 0 \
    --max-val-steps 100 \
    --val-interval-steps 1000 \
    --checkpoint-interval-steps 100 \
    --print-freq 10 \
    --num-basis 64 \
    --prefetch-workers 4 \
    --prefetch-buffer 8 \
    "${RESUME_ARG[@]}"

STATUS=$?
echo "END_TS=$(date -Is) STATUS=${STATUS}"
exit "${STATUS}"
