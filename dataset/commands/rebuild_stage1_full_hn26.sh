#!/usr/bin/env bash
set -euo pipefail

if [[ ${CONFIRM_FULL:-} != YES ]]; then
  echo "Refusing an approximately 1 TiB full build. Set CONFIRM_FULL=YES explicitly." >&2
  exit 2
fi

PROJECT=/path/to/ElectronicStateBench
DATASET=/path/to/shared/HDD_POOL/work/dataset
RHOHD="$DATASET/rhoHD-43K"
PY=${PYTHON:-/path/to/node-local/envs/electrafi-hse/bin/python}
OUT=${OUT_ROOT:-/path/to/node-local/rhoHD-43K_stage1_full}
WORKERS=${WORKERS:-32}

cd "$PROJECT"
mkdir -p "$OUT/samples"
"$PY" dataset/scripts/prepare_rhohd43k_stage1.py \
  --hcd-dir "$RHOHD/raw/abacus_original/converged_h_s" \
  --dm-dir "$RHOHD/raw/abacus_original/converged_dm" \
  --charge-dir "$RHOHD/raw/abacus_original/converged_charge_restart" \
  --ids-file "$RHOHD/processed/legacy_hcd_processed/lists/full/hcd.txt" \
  --output-dir "$OUT/samples" \
  --workers "$WORKERS" \
  --compresslevel 1
