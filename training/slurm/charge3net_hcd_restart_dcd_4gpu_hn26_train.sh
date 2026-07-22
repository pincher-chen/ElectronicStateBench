#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CHARGE3NET_DCD_ROOT=${CHARGE3NET_DCD_ROOT:-${ROOT}/models/charge3net_residual}
PYTHON=${PYTHON:-/path/to/node-local/envs/electrafi-hse/bin/python}
DATA_ROOT=${DATA_ROOT:-/path/to/node-local/EdenGNN_hcd_restart_dcd/samples_charge3net_order.txt}
SPLIT_FILE=${SPLIT_FILE:-/path/to/node-local/EdenGNN_hcd_restart_dcd/charge3net_split_electrafi_blacklist.json}
MAX_STEPS=${CHARGE3NET_DCD_STEPS:-200000}
LR=${CHARGE3NET_DCD_LR:-0.0005}
CHECKPOINT_PATH=${CHARGE3NET_DCD_CHECKPOINT:-null}
TRAIN_WORKERS=${CHARGE3NET_DCD_TRAIN_WORKERS:-4}
VAL_WORKERS=${CHARGE3NET_DCD_VAL_WORKERS:-2}
PIN_MEMORY=${CHARGE3NET_DCD_PIN_MEMORY:-true}
BATCH_SIZE=${CHARGE3NET_DCD_BATCH_SIZE:-8}
TRAIN_PROBES=${CHARGE3NET_DCD_TRAIN_PROBES:-500}
VAL_PROBES=${CHARGE3NET_DCD_VAL_PROBES:-1000}
TEST_PROBES=${CHARGE3NET_DCD_TEST_PROBES:-1000}
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_ROOT=${ROOT}/runs/charge3net_hcd_restart_dcd_4gpu
RUN_DIR=${CHARGE3NET_DCD_RUN_DIR:-${RUN_ROOT}/${RUN_ID}}
BACKUP_DIR=${RUN_ROOT}/csv_logs_backup_${RUN_ID}_pre_submit

if [[ ! -s "${DATA_ROOT}" ]]; then
  echo "ERROR: Charge3Net-DCD data list not found: ${DATA_ROOT}" >&2
  exit 1
fi
if [[ ! -s "${SPLIT_FILE}" ]]; then
  echo "ERROR: Charge3Net-DCD split file not found: ${SPLIT_FILE}" >&2
  exit 1
fi

cd "${CHARGE3NET_DCD_ROOT}"

# hn26 GPU 0-3 are used by other jobs; this ablation uses GPU 4-7.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-29784}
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
done < <(find "${RUN_ROOT}" -mindepth 3 -maxdepth 4 -path "*/csv_logs/metrics.csv" -type f 2>/dev/null | sort)

echo "Charge3Net-DCD metrics backup: ${BACKUP_DIR}"
echo "Charge3Net-DCD run dir: ${RUN_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "data_root=${DATA_ROOT}"
echo "split_file=${SPLIT_FILE}"
echo "max_steps=${MAX_STEPS}"
echo "lr=${LR}"
echo "batch_size=${BATCH_SIZE}"
echo "train_probes=${TRAIN_PROBES}"
echo "val_probes=${VAL_PROBES}"
echo "test_probes=${TEST_PROBES}"
echo "train_workers=${TRAIN_WORKERS}"
echo "val_workers=${VAL_WORKERS}"
echo "pin_memory=${PIN_MEMORY}"

"${PYTHON}" src/train_from_config.py \
  -cd configs/charge3net \
  -cn train_hcd_restart_dcd_e3.yaml \
  checkpoint_path="${CHECKPOINT_PATH}" \
  steps="${MAX_STEPS}" \
  nprocs=4 \
  batch_size="${BATCH_SIZE}" \
  lr="${LR}" \
  data.data_root="${DATA_ROOT}" \
  data.split_file="${SPLIT_FILE}" \
  data.train_workers="${TRAIN_WORKERS}" \
  data.val_workers="${VAL_WORKERS}" \
  data.pin_memory="${PIN_MEMORY}" \
  data.train_probes="${TRAIN_PROBES}" \
  data.val_probes="${VAL_PROBES}" \
  data.test_probes="${TEST_PROBES}" \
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
if [[ -n "${rank_log}" && "${CHARGE3NET_DCD_INTERNAL_TAIL:-1}" != "0" ]]; then
  echo "Charge3Net-DCD live training log: ${rank_log}"
  stdbuf -oL tail -n "${CHARGE3NET_DCD_TAIL_LINES:-40}" -F "${rank_log}" --pid="${train_pid}" &
  tail_pid=$!
elif [[ -n "${rank_log}" ]]; then
  echo "Charge3Net-DCD live training log: ${rank_log} (internal tail disabled)"
else
  echo "WARNING: Charge3Net-DCD live training log was not found under ${RUN_DIR}" >&2
fi

set +e
wait "${train_pid}"
status=$?
if [[ -n "${tail_pid}" ]]; then
  wait "${tail_pid}" 2>/dev/null || true
fi
exit "${status}"
