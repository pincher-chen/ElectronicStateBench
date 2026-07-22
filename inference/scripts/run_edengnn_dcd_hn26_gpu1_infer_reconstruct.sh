#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
EDEN_ROOT=${EDEN_ROOT:-${ROOT}/models/edengnn}
PYTHON=/path/to/node-local/envs/electrafi-hse/bin/python

CHECKPOINT=${ROOT}/runs/edengnn_hcd_restart_dcd_paper_solver/paper_solver_lmax6_nc4_4gpu_gpu4-7_resume_w0_20260711_111143/train/200297/checkpoint.pt

IDS_FILE=${ROOT}/inference/manifests/edengnn_dcd_test1999_present.ids
SAMPLES_FILE=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_samples.txt
SPLIT_FILE=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_split.json
PROBE_COUNTS=${ROOT}/inference/manifests/edengnn_dcd_test1999_present_probe_counts.csv

RUN_ROOT=/path/to/node-local/inference_outputs/edengnn_dcd_paper_step297900_test1997
PRED_DIR=${RUN_ROOT}/pred_dcd_npy
RESTART_DIR=/path/to/node-local/inference_outputs/edengnn_dcd_paper_step297900_restart_double_test1997
LOG_ROOT=${ROOT}/inference/logs/edengnn_dcd_paper_step297900_test1997_gpu1

mkdir -p "${RUN_ROOT}" "${PRED_DIR}" "${RESTART_DIR}" "${LOG_ROOT}"

{
  echo "started=$(date '+%F %T')"
  echo "host=$(hostname)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "checkpoint=${CHECKPOINT}"
  echo "checkpoint_sha256=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
  echo "ids_file=${IDS_FILE}"
  echo "samples=$(wc -l < "${IDS_FILE}")"
  echo "pred_dir=${PRED_DIR}"
  echo "restart_dir=${RESTART_DIR}"
} | tee "${RUN_ROOT}/provenance.txt"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-29851}
export WORLD_SIZE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

cd "${EDEN_ROOT}"
"${PYTHON}" src/test_from_config.py \
  -cd configs/charge3net \
  -cn train_hcd_restart_dcd_paper_solver \
  nprocs=1 \
  checkpoint_path="${CHECKPOINT}" \
  cube_dir="${PRED_DIR}" \
  log_dir="${LOG_ROOT}/test_run" \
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

cd "${ROOT}"
"${PYTHON}" inference/scripts/postprocess/reconstruct_edengnn_dcd_to_abacus_restart.py \
  --ids-file "${IDS_FILE}" \
  --pred-dir "${PRED_DIR}/cubes" \
  --target-dir /path/to/node-local/EdenGNN_hcd_restart_dcd \
  --template-dir /path/to/node-local/HCD_restart_density/full/charge3net_cubes \
  --out-root "${RESTART_DIR}"

date '+finished=%F %T' | tee -a "${RUN_ROOT}/provenance.txt"
