#!/usr/bin/env bash
# Throttled submission of all E5 interpolation cases (skips cases already submitted or with output).
set -uo pipefail
# Usage: PARTITION=<slurm partition> bash e5_submit.sh <ESB_WORK_ROOT>/scf_init_benchmark_1999/e5_interp
ROOT=${1:?usage: PARTITION=... bash e5_submit.sh <e5_interp directory>}
PARTITION=${PARTITION:?set PARTITION to the Slurm partition}
MAX=${MAX:-80}
mapfile -t SCRIPTS < <(find "$ROOT" -mindepth 3 -maxdepth 3 -name '*_single.sh' | sort)
echo "[$(date -Is)] scripts=${#SCRIPTS[@]} max=$MAX"
for s in "${SCRIPTS[@]}"; do
  d=$(dirname "$s"); n=$(basename "$s" _single.sh)
  if compgen -G "$d/OUT.*/running_scf.log" >/dev/null || [[ -f "$d/submitted" ]]; then continue; fi
  while (( $(squeue -h -u "$USER" -o '%j' | grep -c '^e5_') >= MAX )); do sleep 30; done
  np=$(grep -oP '(?<=NPROC=)\d+' "$d/.case.env"); nn=$(grep -oP '(?<=NNODES=)\d+' "$d/.case.env")
  (cd "$d" && sbatch -p "$PARTITION" -N "$nn" -n "$np" -J "$n" "$s" && date -Is > submitted) || echo "[FAIL] $n"
  sleep 0.3
done
echo "[$(date -Is)] all submitted"
