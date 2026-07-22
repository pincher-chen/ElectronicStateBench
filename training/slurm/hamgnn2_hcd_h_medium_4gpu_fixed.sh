#!/bin/bash
# HamGNN-H medium 4GPU on fixed H graph cache.
# Run via: nohup srun --jobid=199663 --overlap bash jobs/hamgnn2_hcd_h_medium_4gpu_fixed.sh \
#               > logs/hamgnn2_hcd_h_medium_4gpu_fixed_<TS>.out 2>&1 &
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "${ROOT}"
mkdir -p logs runs/hamgnn2_hcd_h_medium_4gpu_fixed/checkpoints

echo "job_id=${SLURM_JOB_ID:-none}"
echo "node=${SLURM_NODELIST:-$(hostname)}"
echo "start=$(date)"
nvidia-smi || true

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL
export NCCL_NVLS_ENABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV,TUNING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR=$(hostname -i 2>/dev/null | awk '{print $1}')
export MASTER_PORT=${MASTER_PORT:-29506}

export MPLCONFIGDIR=/tmp/mplconfig_hamgnn2_medium_4gpu_fixed_$$
export PYTHONPATH=${ROOT}/models:${PYTHONPATH:-}
mkdir -p "$MPLCONFIGDIR"

PYBIN_LOCAL=/path/to/node-local/envs/hamnew/bin/python
PYBIN_LUSTRE=/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python
if [[ -x "$PYBIN_LOCAL" ]]; then
  PYBIN="$PYBIN_LOCAL"
  echo "Using node-local conda env: $PYBIN"
else
  PYBIN="$PYBIN_LUSTRE"
  echo "WARN: /ssd env not found, fallback to Lustre: $PYBIN"
fi

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "python=$PYBIN"
CONFIG=${CONFIG:-training/configs/hamgnn2_hcd_h_medium_4gpu_fixed.yaml}
echo "config=${CONFIG}"
echo "run_dir=runs/hamgnn2_hcd_h_medium_4gpu_fixed"

"$PYBIN" -m hamgnn2.main \
  --config "${CONFIG}"

echo "end=$(date)"
nvidia-smi || true
