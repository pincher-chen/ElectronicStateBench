#!/usr/bin/env bash
# Copy the selected full multitask-ready layer from hn29 and hn26.
set -euo pipefail

DATASET=${DATASET:-/path/to/rhoHD-43K}
DEST=${DEST:-${DATASET}/processed/multitask_ready_v1}
REPO=${REPO:-/path/to/ElectronicStateBench}
PYTHON=${PYTHON:-/path/to/shared/HDD_POOL/sf_install/miniconda3/envs/electrafi-hse/bin/python}
MODE=${1:-all}
DRY_RUN=${DRY_RUN:-0}

case "$MODE" in
  operators|charge|all|finalize) ;;
  *) echo "Usage: $0 [operators|charge|all|finalize]" >&2; exit 2 ;;
esac

if [[ "$MODE" != finalize && "$DRY_RUN" != 1 && "${CONFIRM_FULL_READY:-}" != YES ]]; then
  echo "This operation copies about 2.907 TB." >&2
  echo "Set CONFIRM_FULL_READY=YES, or use DRY_RUN=1." >&2
  exit 2
fi

mkdir -p "$DEST" "$DEST/source_metadata" "$DEST/quality_masks"
echo "start=$(date --iso-8601=seconds) mode=$MODE dry_run=$DRY_RUN"
echo "dataset=$DATASET"
echo "destination=$DEST"
trap 'rc=$?; echo "end=$(date --iso-8601=seconds) rc=$rc"' EXIT

copy_operators() {
  ssh hn29 bash -s -- "$DEST" "$DRY_RUN" <<'REMOTE'
set -euo pipefail
dest=$1
dry_run=$2
src=/path/to/node-local/HCD_processed/full/matrix_dm_fixed
mkdir -p "$dest/operators_npz" "$dest/source_metadata/hn29_matrix_dm_fixed"
opts=(-a --partial --human-readable --info=progress2)
if [[ "$dry_run" == 1 ]]; then opts+=(--dry-run); fi
rsync "${opts[@]}" --prune-empty-dirs \
  --include='*/' \
  --include='rh.npz' --include='rs.npz' --include='rdm.npz' \
  --include='lat.dat' --include='rlat.dat' \
  --include='site_positions.dat' --include='frac_positions.dat' \
  --include='element.dat' --include='orbital_types.dat' --include='info.json' \
  --exclude='*' "$src/" "$dest/operators_npz/"
rsync "${opts[@]}" "$src/manifest.csv" "$src/summary.json" \
  "$dest/source_metadata/hn29_matrix_dm_fixed/"
REMOTE
}

copy_charge() {
  ssh hn26 bash -s -- "$DEST" "$DRY_RUN" <<'REMOTE'
set -euo pipefail
dest=$1
dry_run=$2
src=/path/to/node-local/HCD_restart_density/full
mkdir -p "$dest/charge3net_cubes" "$dest/source_metadata/hn26_restart_density"
opts=(-a --partial --human-readable --info=progress2)
if [[ "$dry_run" == 1 ]]; then opts+=(--dry-run); fi
rsync "${opts[@]}" "$src/charge3net_cubes/" "$dest/charge3net_cubes/"
rsync "${opts[@]}" \
  "$src/manifest.csv" "$src/summary.json" \
  "$src/charge3net_split.json" \
  "$src/charge3net_split_electrafi_blacklist.json" \
  "$src/charge3net_split_electrafi_blacklist_summary.json" \
  "$dest/source_metadata/hn26_restart_density/"
REMOTE
}

finalize() {
  cp -p "$REPO/data/electrafi_hcd_bad_train_files_20260627.txt" \
    "$DEST/quality_masks/legacy_electrafi_bad_train_files_20260627.txt"
  "$PYTHON" "$DATASET/scripts/build_multitask_ready_manifest.py" \
    --root "$DEST" \
    --split "$DATASET/processed/legacy_hcd_processed/lists/full/split.json" \
    --legacy-electrafi-blacklist \
      "$DEST/quality_masks/legacy_electrafi_bad_train_files_20260627.txt"
}

case "$MODE" in
  operators) copy_operators ;;
  charge) copy_charge ;;
  all)
    copy_operators &
    operators_pid=$!
    copy_charge &
    charge_pid=$!
    operators_rc=0
    charge_rc=0
    wait "$operators_pid" || operators_rc=$?
    wait "$charge_pid" || charge_rc=$?
    if (( operators_rc != 0 || charge_rc != 0 )); then
      echo "Copy failed: operators_rc=${operators_rc} charge_rc=${charge_rc}" >&2
      exit 1
    fi
    if [[ "$DRY_RUN" != 1 ]]; then finalize; fi
    ;;
  finalize) finalize ;;
esac
