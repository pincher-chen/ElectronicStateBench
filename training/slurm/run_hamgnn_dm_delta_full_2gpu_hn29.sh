#!/bin/bash
# Launch inside the already allocated two-H100 job on hn29:
#   srun --jobid=201189 --overlap bash jobs/run_hamgnn_dm_delta_full_2gpu_hn29.sh
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "$ROOT"

RUN_DIR=runs/hamgnn_dm_delta_full_hn29
mkdir -p "$RUN_DIR/checkpoints" logs

export PYTHONPATH="$ROOT/models:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mplconfig_hamgnn_dm_delta_${SLURM_JOB_ID:-manual}_$$"
mkdir -p "$MPLCONFIGDIR"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=localhost
export MASTER_PORT="${MASTER_PORT:-29629}"

PYBIN=/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python
LOG="logs/hamgnn_dm_delta_full_hn29_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S).out"

echo "start=$(date) node=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-unset}" | tee -a "$LOG"
CONFIG=${CONFIG:-training/configs/hamgnn_dm_delta_full_hn26.yaml}
echo "python=$PYBIN config=${CONFIG}" | tee -a "$LOG"

exec "$PYBIN" -m torch.distributed.run \
  --nproc_per_node=2 --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m hamgnn_dm_delta.main \
  --config "${CONFIG}" \
  2>&1 | tee -a "$LOG"
