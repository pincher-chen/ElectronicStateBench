#!/bin/bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
SPLIT_DIR=${SPLIT_DIR:-/path/to/node-local/HCD_restart_density/full/electrafi}
RUN_DIR=${RUN_DIR:-runs/electrafi_hcd_restart_full_4gpu}
WARMUP_DIR=${WARMUP_DIR:-runs/electrafi_hcd_restart_full_4gpu_warmup}
BAD_TRAIN_FILE=${BAD_TRAIN_FILE:-data/electrafi_hcd_bad_train_files_20260627.txt}

cd "${ROOT}"
mkdir -p logs "${RUN_DIR}/checkpoints"

echo "job_id=${SLURM_JOB_ID:-none}"
echo "node=${SLURM_NODELIST:-$(hostname)}"
echo "start=$(date)"
hostname
nvidia-smi || true

if [[ ! -s "${SPLIT_DIR}/train.txt" || ! -s "${SPLIT_DIR}/val.txt" || ! -s "${SPLIT_DIR}/test.txt" ]]; then
  echo "ERROR: ElectraFI restart split files missing under ${SPLIT_DIR}" >&2
  exit 1
fi
if [[ ! -s "${BAD_TRAIN_FILE}" ]]; then
  echo "ERROR: blacklist not found: ${BAD_TRAIN_FILE}" >&2
  exit 1
fi

if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
  source /etc/profile.d/modules.sh
fi
module unload CUDA 2>/dev/null || true
module load CUDA/11.8

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4,5,6,7

export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_NVLS_ENABLE=1
export NCCL_MIN_NCHANNELS=4
export NCCL_SOCKET_IFNAME=lo
export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-29514}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${ROOT}/third_party/ELECTRAFI:${PYTHONPATH:-}
export KEOPS_CACHE_FOLDER=${ROOT}/logs/keops_cache_restart_4gpu
mkdir -p "$KEOPS_CACHE_FOLDER"
KEOPS_CVD_TAG=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '_')
KEOPS_BUILD_DIR="${KEOPS_CACHE_FOLDER}/Linux_$(hostname)_$(uname -r)_p3.9.0_CUDA_VISIBLE_DEVICES_${KEOPS_CVD_TAG}"
mkdir -p "$KEOPS_BUILD_DIR"

PYBIN_LOCAL=/path/to/node-local/envs/electrafi-hse/bin/python
PYBIN_LUSTRE=/path/to/shared/HDD_POOL/sf_install/miniconda3/envs/electrafi-hse/bin/python
if [[ -x "$PYBIN_LOCAL" ]]; then
  PYBIN="$PYBIN_LOCAL"
else
  PYBIN="$PYBIN_LUSTRE"
fi

BACKUP_DIR="${RUN_DIR}/csv_logs_backup_$(date +%Y%m%d_%H%M%S)_pre_submit"
mkdir -p "${BACKUP_DIR}"
while IFS= read -r metrics_csv; do
  rel_path=${metrics_csv#"${RUN_DIR}/"}
  backup_name=${rel_path//\//__}
  cp -p "${metrics_csv}" "${BACKUP_DIR}/${backup_name}"
done < <(find "${RUN_DIR}" -path "*/csv_logs/metrics.csv" -type f 2>/dev/null | sort)

echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Using python=${PYBIN}"
echo "split_dir=${SPLIT_DIR}"
echo "blacklist=${BAD_TRAIN_FILE}"
echo "metrics backup=${BACKUP_DIR}"
echo "KeOps build dir: $KEOPS_BUILD_DIR"

echo "=== Phase 1: KeOps warmup (single process) start=$(date) ==="
$PYBIN \
  training/scripts/run_electrafi_trainer_pilot.py \
  --train-list "$SPLIT_DIR/train.txt" \
  --val-list "$SPLIT_DIR/val.txt" \
  --test-list "$SPLIT_DIR/test.txt" \
  --valence-overrides-file "$SPLIT_DIR/valence_overrides.txt" \
  --output-dir "$WARMUP_DIR" \
  --train-size 4 \
  --val-size 2 \
  --test-size 2 \
  --max-epochs 1 \
  --max-steps 2 \
  --limit-val-batches 1.0 \
  --limit-test-batches 1.0 \
  --num-sanity-val-steps 2 \
  --skip-test \
  --devices 1 \
  --strategy auto \
  --num-workers 4 \
  --eval-num-workers 0 \
  --prefetch-factor 2 || echo "WARN: warmup exited non-zero (continuing if cache populated)"
echo "=== Phase 1: KeOps warmup done=$(date) ==="

echo "=== Phase 2: 4-GPU DDP restart-density training start=$(date) ==="
$PYBIN \
  training/scripts/run_electrafi_trainer_pilot.py \
  --train-list "$SPLIT_DIR/train.txt" \
  --val-list "$SPLIT_DIR/val.txt" \
  --test-list "$SPLIT_DIR/test.txt" \
  --valence-overrides-file "$SPLIT_DIR/valence_overrides.txt" \
  --output-dir "$RUN_DIR" \
  --train-size 0 \
  --val-size 0 \
  --test-size 0 \
  --max-epochs 50 \
  --max-steps -1 \
  --max-time 06:00:00:00 \
  --limit-val-batches 1.0 \
  --limit-test-batches 1.0 \
  --num-sanity-val-steps 0 \
  --devices 4 \
  --strategy ddp \
  --num-workers 4 \
  --eval-num-workers 0 \
  --prefetch-factor 1 \
  --persistent-workers \
  --enable-checkpointing \
  --checkpoint-save-top-k 3 \
  --checkpoint-every-n-epochs 1 \
  --exclude-train-files "$BAD_TRAIN_FILE"

echo "end=$(date)"
nvidia-smi || true
