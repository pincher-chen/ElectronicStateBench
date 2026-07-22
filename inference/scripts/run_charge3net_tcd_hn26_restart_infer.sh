#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="/path/to/node-local/envs/electrafi-hse/bin/python"
CHARGE3NET_ROOT=${CHARGE3NET_ROOT:-${ROOT}/models/charge3net_direct}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MASTER_PORT="${MASTER_PORT:-29831}"
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export PYTHONUNBUFFERED=1

OUT_ROOT="/path/to/node-local/inference_outputs/charge3net_tcd_npy_test1999_hn26_restart"
LOG_DIR="${ROOT}/inference/logs/charge3net_tcd_test1999_hn26_restart"

mkdir -p "${OUT_ROOT}" "${LOG_DIR}"
cd "${CHARGE3NET_ROOT}"

"${PY}" src/test_from_config.py \
  -cd "${ROOT}/runs/charge3net_hcd_restart_full_4gpu/20260707_094356/.hydra" \
  -cn config \
  checkpoint_path="${ROOT}/runs/charge3net_hcd_restart_full_4gpu/20260707_094356/200297/checkpoint.pt" \
  nprocs=4 batch_size=1 data.batch_size=1 \
  data.data_root="${ROOT}/inference/manifests/charge3net_tcd_test1999_hn26_restart_cubes.txt" \
  data.split_file="${ROOT}/inference/manifests/charge3net_tcd_test1999_hn26_restart_split.json" \
  data.grid_size_file="${ROOT}/inference/manifests/charge3net_tcd_test1999_hn26_restart_probe_counts.csv" \
  data.test_probes=null data.train_workers=0 data.val_workers=0 data.pin_memory=false data.distributed_val=true \
  data.max_grid_construction_size=5000000 \
  cube_dir="${OUT_ROOT}" \
  hydra.run.dir="${LOG_DIR}" \
  log_dir="${LOG_DIR}"
