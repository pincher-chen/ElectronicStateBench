#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CHARGE3NET_DCD_ROOT=${CHARGE3NET_DCD_ROOT:-${ROOT}/models/charge3net_residual}
PYTHON=/path/to/node-local/envs/electrafi-hse/bin/python

CHECKPOINT=${ROOT}/runs/charge3net_hcd_restart_dcd_4gpu/20260712_233211_v2_enorm_p2048_resume_nopin/200297/checkpoint.pt

SHARD=${CHARGE3NET_DCD_SHARD:?set CHARGE3NET_DCD_SHARD, e.g. 00-of-03}
GPU=${CHARGE3NET_DCD_GPU:?set CHARGE3NET_DCD_GPU, e.g. 1}
PORT=${CHARGE3NET_DCD_MASTER_PORT:-29871}

if [[ -f "${ROOT}/inference/manifests/charge3net_dcd_missing_samples.${SHARD}.txt" ]]; then
  SAMPLES_FILE=${ROOT}/inference/manifests/charge3net_dcd_missing_samples.${SHARD}.txt
  SPLIT_FILE=${ROOT}/inference/manifests/charge3net_dcd_missing_split.${SHARD}.json
  PROBE_COUNTS=${ROOT}/inference/manifests/charge3net_dcd_missing_probe_counts.${SHARD}.csv
else
  SAMPLES_FILE=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_samples.${SHARD}.txt
  SPLIT_FILE=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_split.${SHARD}.json
  PROBE_COUNTS=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_probe_counts.${SHARD}.csv
fi

RUN_ROOT=/path/to/node-local/inference_outputs/charge3net_dcd_step200297_test1997
PRED_DIR=${RUN_ROOT}/pred_dcd_npy
LOG_ROOT=${ROOT}/inference/logs/charge3net_dcd_step200297_test1997_${SHARD}_gpu${GPU}

mkdir -p "${RUN_ROOT}" "${PRED_DIR}" "${LOG_ROOT}"

{
  echo "started=$(date '+%F %T')"
  echo "host=$(hostname)"
  echo "shard=${SHARD}"
  echo "gpu=${GPU}"
  echo "checkpoint=${CHECKPOINT}"
  echo "checkpoint_sha256=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
  echo "samples_file=${SAMPLES_FILE}"
  echo "samples=$(wc -l < "${SAMPLES_FILE}")"
  echo "pred_dir=${PRED_DIR}"
} | tee "${LOG_ROOT}/provenance.txt"

export CUDA_VISIBLE_DEVICES=${GPU}
export MASTER_ADDR=localhost
export MASTER_PORT=${PORT}
export WORLD_SIZE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

cd "${CHARGE3NET_DCD_ROOT}"
"${PYTHON}" src/test_from_config.py \
  -cd configs/charge3net \
  -cn train_hcd_restart_dcd_e3 \
  nprocs=1 \
  checkpoint_path="${CHECKPOINT}" \
  cube_dir="${PRED_DIR}" \
  log_dir="${LOG_ROOT}/test_run" \
  batch_size=1 \
  data.batch_size=1 \
  data.data_root="${SAMPLES_FILE}" \
  data.split_file="${SPLIT_FILE}" \
  data.grid_size_file="${PROBE_COUNTS}" \
  data.charge_norm_file=/path/to/node-local/EdenGNN_hcd_restart_dcd/charge_norms.csv \
  data.test_probes=null \
  data.train_workers=0 \
  data.val_workers=0 \
  data.pin_memory=false \
  data.distributed_val=false \
  data.max_grid_construction_size=5000000 \
  hydra.run.dir="${LOG_ROOT}/hydra"

date '+finished=%F %T' | tee -a "${LOG_ROOT}/provenance.txt"
