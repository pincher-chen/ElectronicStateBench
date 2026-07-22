#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CHARGE3NET_ROOT=${CHARGE3NET_ROOT:-${ROOT}/models/charge3net_direct}
PYTHON=${PYTHON:-/path/to/node-local/envs/electrafi-hse/bin/python}
DATA_ROOT=${DATA_ROOT:-/path/to/node-local/HCD_restart_density/full/charge3net_all_cubes.txt}
SPLIT_FILE=${SPLIT_FILE:-/path/to/node-local/HCD_restart_density/full/charge3net_split_electrafi_blacklist.json}
MAX_STEPS=${CHARGE3NET_STEPS:-20000}
LR=${CHARGE3NET_LR:-0.0005}
CHECKPOINT_PATH=${CHARGE3NET_CHECKPOINT:-null}
TRAIN_WORKERS=${CHARGE3NET_TRAIN_WORKERS:-4}
VAL_WORKERS=${CHARGE3NET_VAL_WORKERS:-2}
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_ROOT=${ROOT}/runs/charge3net_hcd_restart_full_4gpu
RUN_DIR=${CHARGE3NET_RUN_DIR:-${RUN_ROOT}/${RUN_ID}}
BACKUP_DIR=${RUN_ROOT}/csv_logs_backup_${RUN_ID}_pre_submit

if [[ ! -s "${DATA_ROOT}" ]]; then
  echo "ERROR: Charge3Net data list not found: ${DATA_ROOT}" >&2
  exit 1
fi
if [[ ! -s "${SPLIT_FILE}" ]]; then
  echo "ERROR: Charge3Net split file not found: ${SPLIT_FILE}" >&2
  exit 1
fi

cd "${CHARGE3NET_ROOT}"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-29684}
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "${BACKUP_DIR}"
while IFS= read -r metrics_csv; do
  rel_path=${metrics_csv#"${RUN_ROOT}/"}
  backup_name=${rel_path//\//__}
  cp -p "${metrics_csv}" "${BACKUP_DIR}/${backup_name}"
  log_txt=${metrics_csv%/csv_logs/metrics.csv}/log.txt
  if [[ -f "${log_txt}" ]]; then
    cp -p "${log_txt}" "${BACKUP_DIR}/${backup_name%.csv}.log.txt"
  fi
done < <(find "${RUN_ROOT}" -mindepth 4 -maxdepth 4 -path "*/csv_logs/metrics.csv" -type f 2>/dev/null | sort)

echo "Charge3Net restart metrics backup: ${BACKUP_DIR}"
echo "Charge3Net restart run dir: ${RUN_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "data_root=${DATA_ROOT}"
echo "split_file=${SPLIT_FILE}"
echo "lr=${LR}"
echo "train_workers=${TRAIN_WORKERS}"
echo "val_workers=${VAL_WORKERS}"

"${PYTHON}" src/train_from_config.py \
  -cd configs/charge3net \
  -cn train_abacus_spin1_e3.yaml \
  checkpoint_path="${CHECKPOINT_PATH}" \
  steps="${MAX_STEPS}" \
  nprocs=4 \
  batch_size=8 \
  lr="${LR}" \
  data.data_root="${DATA_ROOT}" \
  data.split_file="${SPLIT_FILE}" \
  data.train_workers="${TRAIN_WORKERS}" \
  data.val_workers="${VAL_WORKERS}" \
  data.pin_memory=true \
  data.train_probes=500 \
  data.val_probes=1000 \
  data.test_probes=1000 \
  data.distributed_val=true \
  hydra.run.dir="${RUN_DIR}" &
train_pid=$!

rank_log=""
for _ in $(seq 1 120); do
  rank_log=$(find "${RUN_DIR}" -mindepth 2 -maxdepth 2 -name log.txt -type f 2>/dev/null | sort | head -n 1 || true)
  if [[ -n "${rank_log}" ]]; then
    break
  fi
  sleep 1
done

tail_pid=""
if [[ -n "${rank_log}" && "${CHARGE3NET_INTERNAL_TAIL:-1}" != "0" ]]; then
  echo "Charge3Net live training log: ${rank_log}"
  stdbuf -oL tail -n "${CHARGE3NET_TAIL_LINES:-40}" -F "${rank_log}" --pid="${train_pid}" &
  tail_pid=$!
elif [[ -n "${rank_log}" ]]; then
  echo "Charge3Net live training log: ${rank_log} (internal tail disabled)"
else
  echo "WARNING: Charge3Net live training log was not found under ${RUN_DIR}" >&2
fi

set +e
wait "${train_pid}"
status=$?
if [[ -n "${tail_pid}" ]]; then
  wait "${tail_pid}" 2>/dev/null || true
fi
exit "${status}"
