#!/usr/bin/env bash
set -euo pipefail

# Run HamGNN matrix export on hn29 through an existing Slurm allocation.
#
# Usage examples:
#   bash inference/scripts/run_hamgnn_matrix_export_hn29.sh hamgnn_h_direct 209320 4
#   bash inference/scripts/run_hamgnn_matrix_export_hn29.sh hamgnn_dm_direct 201189 2
#   bash inference/scripts/run_hamgnn_matrix_export_hn29.sh hamgnn_dm_delta_last 209320 4
#
# The script splits inference/manifests/test1999.ids into N shards and launches
# one single-GPU exporter per shard. Outputs are ABACUS-readable CSR files.

MODEL="${1:?model name required}"
JOBID="${2:?Slurm job id required}"
NGPU="${3:?number of shard/GPU workers required}"

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python"
IDS="${ROOT}/inference/manifests/test1999.ids"
SPLIT_DIR="${ROOT}/inference/manifests/splits_${MODEL}_${NGPU}"
LOG_DIR="${ROOT}/inference/logs/${MODEL}"
OUT_ROOT="${ROOT}/inference/outputs"

mkdir -p "${SPLIT_DIR}" "${LOG_DIR}" "${OUT_ROOT}"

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

case "${MODEL}" in
  hamgnn_h_direct)
    CONFIG="${ROOT}/configs/hamgnn2_hcd_h_medium_4gpu_fixed.yaml"
    CHECKPOINT="${ROOT}/runs/hamgnn2_hcd_h_medium_4gpu_fixed/checkpoints/step-step=364999.ckpt"
    GRAPH_DIR="/path/to/node-local/HCD_processed/full/hamgnn_h_graph_fixed"
    BASIS_DEF="/path/to/node-local/HCD_processed/full/hamgnn_h_graph_fixed/basis_def_override.json"
    CSR_NAME="hrs1_nao.csr"
    MATRIX_LABEL="H"
    OUT_DIR="${OUT_ROOT}/hamgnn_h_direct_step364999_test1999"
    ;;
  hamgnn_dm_direct)
    CONFIG="${ROOT}/configs/hamgnn_dm_constrained_full_2gpu_hn29_fixed.yaml"
    CHECKPOINT="${ROOT}/runs/hamgnn_dm_constrained_full_2gpu_fixed/checkpoints/step-step=404999.ckpt"
    GRAPH_DIR="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed"
    BASIS_DEF="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed/basis_def_override.json"
    CSR_NAME="dmrs1_nao.csr"
    MATRIX_LABEL="DM"
    OUT_DIR="${OUT_ROOT}/hamgnn_dm_direct_step404999_test1999"
    ;;
  hamgnn_dm_delta_last)
    CONFIG="${ROOT}/configs/hamgnn_dm_delta_full_hn26.yaml"
    CHECKPOINT="${ROOT}/runs/hamgnn_dm_delta_full_hn26/checkpoints/last.ckpt"
    GRAPH_DIR="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed"
    BASIS_DEF="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed/basis_def_override.json"
    CSR_NAME="dmrs1_nao.csr"
    MATRIX_LABEL="DM"
    # Explicit D1 + predicted-delta restoration.  The prior directory contains
    # an audit-preserved residual-only export and must not be used by ABACUS.
    OUT_DIR="${OUT_ROOT}/hamgnn_dm_delta_d1plusdelta_last_test1999"
    ;;
  hamgnn_dm_delta_step404999)
    CONFIG="${ROOT}/configs/hamgnn_dm_delta_full_hn26.yaml"
    CHECKPOINT="${ROOT}/runs/hamgnn_dm_delta_full_hn26/checkpoints/step-step=404999.ckpt"
    GRAPH_DIR="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed"
    BASIS_DEF="/path/to/node-local/HCD_processed/full/hamgnn_dm_graph_fixed/basis_def_override.json"
    CSR_NAME="dmrs1_nao.csr"
    MATRIX_LABEL="DM"
    OUT_DIR="${OUT_ROOT}/hamgnn_dm_delta_step404999_test1999"
    ;;
  *)
    echo "Unknown MODEL=${MODEL}" >&2
    exit 2
    ;;
esac

mkdir -p "${OUT_DIR}"

for ((i=0; i<NGPU; i++)); do
  SHARD="${SPLIT_DIR}/ids.$(printf '%02d' "${i}")-of-$(printf '%02d' "${NGPU}").txt"
  LOG="${LOG_DIR}/worker$(printf '%02d' "${i}")-of-$(printf '%02d' "${NGPU}").log"
  RUN_SH="${LOG_DIR}/worker$(printf '%02d' "${i}")-of-$(printf '%02d' "${NGPU}").sh"
  cat >"${RUN_SH}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "${ROOT}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT}/models:${ROOT}/dataset/scripts:${ROOT}/inference/scripts/export:\${PYTHONPATH:-}"
echo "start=\$(date)"
echo "host=\$(hostname) CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-none}"
"${PY}" inference/scripts/export/export_hamgnn_h_csr.py \\
  --config "${CONFIG}" \\
  --checkpoint "${CHECKPOINT}" \\
  --graph-dir "${GRAPH_DIR}" \\
  --basis-def "${BASIS_DEF}" \\
  --ids-file "${SHARD}" \\
  --out-dir "${OUT_DIR}" \\
  --csr-name "${CSR_NAME}" \\
  --matrix-label "${MATRIX_LABEL}" \\
  --source prediction
echo "end=\$(date)"
EOF
  chmod +x "${RUN_SH}"
  echo "launch ${MODEL} shard ${i}/${NGPU}: ${SHARD}"
  srun --jobid="${JOBID}" --nodes=1 --ntasks=1 --gres=gpu:1 bash "${RUN_SH}" >"${LOG}" 2>&1 &
done

wait
echo "done ${MODEL}; output=${OUT_DIR}; logs=${LOG_DIR}"
