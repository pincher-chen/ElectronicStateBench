#!/bin/bash
# HamGNN-DM constrained full training on fixed graph cache.
# Run via: srun --jobid=<alloc_id> --overlap bash jobs/_run_hamgnn_dm_full_2gpu_fixed.sh
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "${ROOT}"
mkdir -p logs runs/hamgnn_dm_constrained_full_2gpu_fixed/checkpoints

echo "start=$(date)  node=$(hostname)  CVD=${CUDA_VISIBLE_DEVICES:-unset}"

export PYTHONPATH=${ROOT}/models:${PYTHONPATH:-}
export MPLCONFIGDIR=/tmp/mplconfig_hamgnn_dm_full_fixed_$$
mkdir -p "$MPLCONFIGDIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-29512}

PYBIN_LOCAL=/path/to/node-local/envs/hamnew/bin/python
PYBIN_LUSTRE=/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python
if [[ -x "$PYBIN_LOCAL" ]]; then
  PYBIN="$PYBIN_LOCAL"
  TORCHRUN=/path/to/node-local/envs/hamnew/bin/torchrun
  echo "Using node-local conda env: $PYBIN"
else
  PYBIN="$PYBIN_LUSTRE"
  TORCHRUN=/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/torchrun
  echo "WARN: /ssd env not found, fallback to Lustre: $PYBIN"
fi

echo "python=$PYBIN"
echo "torchrun=${PYBIN} -m torch.distributed.run"
CONFIG=${CONFIG:-training/configs/hamgnn_dm_constrained_full_2gpu_hn29_fixed.yaml}
echo "config=${CONFIG}"

"$PYBIN" -m torch.distributed.run --nproc_per_node=2 --master_addr=localhost --master_port="$MASTER_PORT" \
  -m hamgnn2.main \
  --config "${CONFIG}"

echo "exit_code=$?"
echo "end=$(date)"
