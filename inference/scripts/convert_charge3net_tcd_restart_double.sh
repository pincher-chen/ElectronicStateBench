#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "${ROOT}"

IDS="inference/manifests/test1999.ids"
PRED_DIR="inference/outputs/charge3net_tcd_npy_test1999/cubes"
TEMPLATE_DIR="inference/inputs/charge3net_tcd_template_cubes"
REFERENCE_RESTART_ROOT="inference/inputs/remote_converged_charge_restart_raw"
OUT_ROOT="inference/outputs/charge3net_tcd_restart_double_test1999"

need=$(grep -cve '^[[:space:]]*$' "${IDS}")
have=0
if [ -d "${PRED_DIR}" ]; then
  have=$(find "${PRED_DIR}" -maxdepth 1 -type f -name '*.cube.npy' | wc -l)
fi

if [ "${have}" -ne "${need}" ]; then
  echo "Charge3Net-TCD npy predictions are incomplete: ${have}/${need}" >&2
  echo "Wait for local inference to finish before restart conversion." >&2
  exit 2
fi

/path/to/shared/HDD_POOL/sf_install/miniconda3/envs/electrafi-hse/bin/python \
  inference/scripts/postprocess/convert_charge3net_npy_to_abacus_restart.py \
  --ids-file "${IDS}" \
  --pred-dir "${PRED_DIR}" \
  --template-dir "${TEMPLATE_DIR}" \
  --reference-restart-root "${REFERENCE_RESTART_ROOT}" \
  --out-root "${OUT_ROOT}"

echo "done: ${OUT_ROOT}"
