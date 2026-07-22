#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/ElectronicStateBench
DATASET=/path/to/shared/HDD_POOL/work/dataset
RHOHD="$DATASET/rhoHD-43K"
PY=${PYTHON:-/path/to/node-local/envs/electrafi-hse/bin/python}
OUT=${OUT_ROOT:-/path/to/node-local/rhoHD-43K_golden10_rebuild/stage1}
WORKERS=${WORKERS:-8}

cd "$PROJECT"
mkdir -p "$OUT/samples"
"$PY" dataset/scripts/prepare_rhohd43k_stage1.py \
  --hcd-dir "$RHOHD/raw/abacus_original/converged_h_s" \
  --dm-dir "$RHOHD/raw/abacus_original/converged_dm" \
  --charge-dir "$RHOHD/raw/abacus_original/converged_charge_restart" \
  --ids-file data/manifests/golden10.ids \
  --output-dir "$OUT/samples" \
  --workers "$WORKERS" \
  --compresslevel 1

"$PY" dataset/scripts/validate_rhohd43k_stage1.py \
  --stage1-dir "$OUT/samples" \
  --hcd-dir "$RHOHD/raw/abacus_original/converged_h_s" \
  --output-csv "$OUT/validation.csv"
