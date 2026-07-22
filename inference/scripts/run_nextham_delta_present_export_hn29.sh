#!/usr/bin/env bash
set -euo pipefail

JOBID="${1:?Slurm job id required}"
NGPU="${2:?number of shard/GPU workers required}"

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python"
IDS="${ROOT}/inference/manifests/test1999_nextham_sidecar_present.ids"
SPLIT_DIR="${ROOT}/inference/manifests/splits_nextham_h_delta_latest_present_${NGPU}"
LOG_DIR="${ROOT}/inference/logs/nextham_h_delta_latest_present"
OUT_DIR="${ROOT}/inference/outputs/nextham_h_delta_latest_test1999"

CHECKPOINT="${ROOT}/runs/nextham_h_delta_sidecar_full/checkpoints/latest.pt"
GLOBAL_BASIS="${ROOT}/runs/nextham_h_delta_sidecar_full/global_basis_768MiB.json"
GRAPH_ROOT="/path/to/node-local/HCD_processed/full/hamgnn_h_graph_fixed"
SIDECAR_ROOT="/path/to/node-local/HCD_processed/full/nextham_h_delta_sidecar_full"
MATRIX_ROOT="/path/to/node-local/HCD_processed/full/matrix_h_fixed"

mkdir -p "${SPLIT_DIR}" "${LOG_DIR}" "${OUT_DIR}"

"${PY}" - "${IDS}" "${SPLIT_DIR}" "${NGPU}" <<'PY'
from pathlib import Path
import sys

ids = [x.strip() for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
out = Path(sys.argv[2])
n = int(sys.argv[3])
for i in range(n):
    shard = ids[i::n]
    (out / f"ids.{i:02d}-of-{n:02d}.txt").write_text("\n".join(shard) + ("\n" if shard else ""))
print(f"split {len(ids)} ids into {n} shards under {out}")
PY

for ((i=0; i<NGPU; i++)); do
  SHARD="${SPLIT_DIR}/ids.$(printf '%02d' "${i}")-of-$(printf '%02d' "${NGPU}").txt"
  LOG="${LOG_DIR}/worker$(printf '%02d' "${i}")-of-$(printf '%02d' "${NGPU}").job${JOBID}.log"
  srun --jobid="${JOBID}" --nodes=1 --ntasks=1 --gres=gpu:1 bash -lc "
    set -euo pipefail
    cd '${ROOT}'
    export PYTHONUNBUFFERED=1
    export PYTHONPATH='${ROOT}/models:${ROOT}/third_party/NextHAM:${ROOT}/training/scripts:${ROOT}/dataset/scripts:${ROOT}/inference/scripts/export:'\"\${PYTHONPATH:-}\"
    echo start=\$(date)
    echo host=\$(hostname) CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-none}
    '${PY}' inference/scripts/export/export_nextham_delta_h_csr.py \
      --repo-root '${ROOT}' \
      --checkpoint '${CHECKPOINT}' \
      --global-basis-json '${GLOBAL_BASIS}' \
      --graph-root '${GRAPH_ROOT}' \
      --sidecar-root '${SIDECAR_ROOT}' \
      --matrix-root '${MATRIX_ROOT}' \
      --ids-file '${SHARD}' \
      --out-dir '${OUT_DIR}' \
      --num-basis 64
    echo end=\$(date)
  " >"${LOG}" 2>&1 &
done

wait
echo "done nextham_h_delta_latest_present; output=${OUT_DIR}; logs=${LOG_DIR}"
