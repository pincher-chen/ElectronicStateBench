#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
EDEN_ROOT=${EDEN_ROOT:-${ROOT}/models/edengnn}
PYTHON=/path/to/shared/HDD_POOL/sf_install/miniconda3/envs/electrafi-hse/bin/python
DATA_ROOT=${DATA_ROOT:-/path/to/node-local/EdenGNN_hcd_restart_dcd}

RUN_ID=${RUN_ID:-paper_solver_lmax6_nc4_4gpu_$(date +%Y%m%d_%H%M%S)}
OUT_ROOT=${ROOT}/runs/edengnn_hcd_restart_dcd_paper_solver/${RUN_ID}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-}
TRAIN_WORKERS=${TRAIN_WORKERS:-0}
VAL_WORKERS=${VAL_WORKERS:-0}

mkdir -p "${OUT_ROOT}"

for required in \
  "${DATA_ROOT}/samples.txt" \
  "${DATA_ROOT}/split.json" \
  "${DATA_ROOT}/charge_norms.csv"
do
  test -s "${required}"
done

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-29873}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

{
  echo "run_id=${RUN_ID}"
  echo "host=$(hostname)"
  echo "start=$(date '+%F %T')"
  echo "root=${ROOT}"
  echo "data_root=${DATA_ROOT}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
  echo "checkpoint_path=${CHECKPOINT_PATH:-none}"
  echo "train_workers=${TRAIN_WORKERS}"
  echo "val_workers=${VAL_WORKERS}"
  echo "python=${PYTHON}"
  "${PYTHON}" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())
PY
} | tee "${OUT_ROOT}/provenance.txt"

cd "${EDEN_ROOT}"

checkpoint_args=()
if [[ -n "${CHECKPOINT_PATH}" ]]; then
  checkpoint_args=(checkpoint_path="${CHECKPOINT_PATH}")
fi

"${PYTHON}" src/train_from_config.py \
  -cd configs/charge3net \
  -cn train_hcd_restart_dcd_paper_solver \
  nprocs=4 \
  nnodes=1 \
  steps=300000 \
  batch_size=1 \
  lr=0.001 \
  "${checkpoint_args[@]}" \
  data.data_root="${DATA_ROOT}/samples.txt" \
  data.split_file="${DATA_ROOT}/split.json" \
  data.charge_norm_file="${DATA_ROOT}/charge_norms.csv" \
  data.train_workers="${TRAIN_WORKERS}" \
  data.val_workers="${VAL_WORKERS}" \
  data.pin_memory=false \
  data.train_probes=2048 \
  data.val_probes=4096 \
  data.distributed_val=true \
  log_dir="${OUT_ROOT}/train" \
  hydra.run.dir="${OUT_ROOT}/hydra"
