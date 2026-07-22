#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/ElectronicStateBench
RHOHD=/path/to/rhoHD-43K
PY=${PYTHON:-/path/to/shared/HDD_POOL/sf_install/miniconda3/envs/electrafi-hse/bin/python}
WORKERS=${WORKERS:-12}

SOURCE=${SOURCE_ROOT:-$RHOHD/raw/quarantine/superseded_combined_one_step_dm_charge_20260703}
DM_ROOT=${DM_ROOT:-$RHOHD/raw/abacus_original/one_step_dm}
CHARGE_ROOT=${CHARGE_ROOT:-$RHOHD/raw/abacus_original/one_step_charge_restart}

cd "$PROJECT"
"$PY" dataset/scripts/split_rhohd43k_one_step_dm_charge.py \
  --source-root "$SOURCE" \
  --dm-root "$DM_ROOT" \
  --charge-root "$CHARGE_ROOT" \
  --workers "$WORKERS" --compresslevel 1 --resume

"$PY" dataset/scripts/finalize_rhohd43k_one_step_split.py \
  --source-root "$SOURCE" \
  --dm-root "$DM_ROOT" \
  --charge-root "$CHARGE_ROOT"

"$PY" dataset/scripts/validate_rhohd43k_one_step_split.py \
  --dm-root "$DM_ROOT" \
  --charge-root "$CHARGE_ROOT" \
  --output-json "$RHOHD/docs/one_step_split_validation.json" \
  --workers "$WORKERS"
