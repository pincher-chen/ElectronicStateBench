#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="/path/to/node-local/envs/electrafi-hse/bin/python"
cd "${ROOT}"

IDS="inference/manifests/test1999.ids"
PRED_DIR="/path/to/node-local/inference_outputs/charge3net_tcd_npy_test1999_hn26_restart/cubes"
TEMPLATE_DIR="/path/to/node-local/HCD_restart_density/full/charge3net_cubes"
REFERENCE_RESTART_ROOT="/path/to/node-local/HCD_C_restart/extracted"
OUT_ROOT="/path/to/node-local/inference_outputs/charge3net_tcd_restart_double_test1999_hn26_restart"

need=$(grep -cve '^[[:space:]]*$' "${IDS}")
have=0
if [ -d "${PRED_DIR}" ]; then
  have=$(find "${PRED_DIR}" -maxdepth 1 -type f -name '*.cube.npy' | wc -l)
fi

if [ "${have}" -ne "${need}" ]; then
  echo "Charge3Net-TCD hn26 npy predictions are incomplete: ${have}/${need}" >&2
  exit 2
fi

"${PY}" inference/scripts/postprocess/convert_charge3net_npy_to_abacus_restart.py \
  --ids-file "${IDS}" \
  --pred-dir "${PRED_DIR}" \
  --template-dir "${TEMPLATE_DIR}" \
  --reference-restart-root "${REFERENCE_RESTART_ROOT}" \
  --out-root "${OUT_ROOT}"

echo "done: ${OUT_ROOT}"
