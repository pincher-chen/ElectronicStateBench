#!/usr/bin/env bash
set -euo pipefail

# Export NextHAM H0 + delta-H predictions to ABACUS-readable hrs1_nao.csr.
#
# Usage:
#   bash inference/scripts/run_nextham_delta_export_hn29.sh nextham_h_delta_latest 201190 1
#   bash inference/scripts/run_nextham_delta_export_hn29.sh nextham_h_delta_best 209320 4

MODEL="${1:?model name required}"
JOBID="${2:?Slurm job id required}"
NGPU="${3:?number of shard/GPU workers required}"

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python"
IDS="${ROOT}/inference/manifests/test1999.ids"
SPLIT_DIR="${ROOT}/inference/manifests/splits_${MODEL}_${NGPU}"
LOG_DIR="${ROOT}/inference/logs/${MODEL}"
OUT_ROOT="${ROOT}/inference/outputs"

GRAPH_ROOT="/path/to/node-local/HCD_processed/full/hamgnn_h_graph_fixed"
SIDECAR_ROOT="/path/to/node-local/HCD_processed/full/nextham_h_delta_sidecar_full"
MATRIX_ROOT="/path/to/node-local/HCD_processed/full/matrix_h_fixed"
GLOBAL_BASIS="${ROOT}/runs/nextham_h_delta_sidecar_full/global_basis_768MiB.json"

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
  nextham_h_delta_latest)
    CHECKPOINT="${ROOT}/runs/nextham_h_delta_sidecar_full/checkpoints/latest.pt"
    OUT_DIR="${OUT_ROOT}/nextham_h_delta_latest_test1999"
    ;;
  nextham_h_delta_best)
    CHECKPOINT="${ROOT}/runs/nextham_h_delta_sidecar_full/checkpoints/best.pt"
    OUT_DIR="${OUT_ROOT}/nextham_h_delta_best_test1999"
    ;;
  *)
    echo "Unknown MODEL=${MODEL}" >&2
    exit 2
    ;;
esac

for path in "${CHECKPOINT}" "${GLOBAL_BASIS}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 3
  fi
done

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
export PYTHONPATH="${ROOT}/models:${ROOT}/third_party/NextHAM:${ROOT}/training/scripts:${ROOT}/dataset/scripts:${ROOT}/inference/scripts/export:\${PYTHONPATH:-}"
echo "start=\$(date)"
echo "host=\$(hostname) CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-none}"
for path in "${GRAPH_ROOT}" "${SIDECAR_ROOT}" "${MATRIX_ROOT}"; do
  if [ ! -e "\${path}" ]; then
    echo "missing required hn29 path: \${path}" >&2
    exit 3
  fi
done
"${PY}" inference/scripts/export/export_nextham_delta_h_csr.py \\
  --repo-root "${ROOT}" \\
  --checkpoint "${CHECKPOINT}" \\
  --global-basis-json "${GLOBAL_BASIS}" \\
  --graph-root "${GRAPH_ROOT}" \\
  --sidecar-root "${SIDECAR_ROOT}" \\
  --matrix-root "${MATRIX_ROOT}" \\
  --ids-file "${SHARD}" \\
  --out-dir "${OUT_DIR}" \\
  --num-basis 64
echo "end=\$(date)"
EOF
  chmod +x "${RUN_SH}"
  echo "launch ${MODEL} shard ${i}/${NGPU}: ${SHARD}"
  srun --jobid="${JOBID}" --nodes=1 --ntasks=1 --gres=gpu:1 bash "${RUN_SH}" >"${LOG}" 2>&1 &
done

wait
echo "done ${MODEL}; output=${OUT_DIR}; logs=${LOG_DIR}"
