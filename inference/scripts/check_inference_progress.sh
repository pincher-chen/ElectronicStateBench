#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "${ROOT}"

count_files() {
  local dir="$1"
  local name="$2"
  if [ -d "${dir}" ]; then
    find "${dir}" -mindepth 2 -maxdepth 2 -type f -name "${name}" | wc -l
  else
    echo 0
  fi
}

echo "timestamp=$(date -Is)"
echo "hamgnn_dm_delta_last $(count_files inference/outputs/hamgnn_dm_delta_last_test1999 dmrs1_nao.csr)/1999"
echo "hamgnn_dm_direct_step404999 $(count_files inference/outputs/hamgnn_dm_direct_step404999_test1999 dmrs1_nao.csr)/1999"
echo "hamgnn_h_direct_step364999 $(count_files inference/outputs/hamgnn_h_direct_step364999_test1999 hrs1_nao.csr)/1999"
echo "nextham_h_delta_latest $(count_files inference/outputs/nextham_h_delta_latest_test1999 hrs1_nao.csr)/1999"
echo "deephe3_h_epoch027_h5 $(count_files inference/outputs/deephe3_h_direct_epoch027_test1999_h5 hamiltonians_pred.h5)/1999"
echo "deephe3_h_epoch027_csr $(count_files inference/outputs/deephe3_h_direct_epoch027_test1999 hrs1_nao.csr)/1999"
if [ -d inference/outputs/charge3net_tcd_npy_test1999/cubes ]; then
  echo "charge3net_tcd_npy $(find inference/outputs/charge3net_tcd_npy_test1999/cubes -maxdepth 1 -type f -name '*.npy' | wc -l)/1999"
else
  echo "charge3net_tcd_npy 0/1999"
fi
echo "charge3net_tcd_restart $(count_files inference/outputs/charge3net_tcd_restart_double_test1999 Scf-Spinoff-H-CHARGE-DENSITY.restart)/1999"
if command -v ssh >/dev/null 2>&1; then
  echo "charge3net_tcd_hn26_restart_npy $(ssh hn26 'find /path/to/node-local/inference_outputs/charge3net_tcd_npy_test1999_hn26_restart/cubes -maxdepth 1 -type f -name "*.cube.npy" 2>/dev/null | wc -l' 2>/dev/null || echo 0)/1999"
  echo "charge3net_tcd_hn26_restart_double $(ssh hn26 'find /path/to/node-local/inference_outputs/charge3net_tcd_restart_double_test1999_hn26_restart -mindepth 2 -maxdepth 3 -type f -name Scf-Spinoff-H-CHARGE-DENSITY.restart 2>/dev/null | wc -l' 2>/dev/null || echo 0)/1999"
fi

if command -v ssh >/dev/null 2>&1; then
  echo
  echo "[hn29 active inference processes]"
  ssh hn29 'ps -u $USER -o pid,ppid,stat,etime,%cpu,%mem,cmd | egrep "export_hamgnn_h_csr|export_nextham_delta_h_csr|test_from_config.py|hamnew/bin/python|electrafi-hse/bin/python" | grep -v egrep' || true
fi
