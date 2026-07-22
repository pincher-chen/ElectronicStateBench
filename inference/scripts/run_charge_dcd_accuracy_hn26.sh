#!/usr/bin/env bash
#SBATCH -p hx
#SBATCH -w hn26
#SBATCH -G 2
#SBATCH -c 16
#SBATCH -J charge_dcd_accuracy
#SBATCH -o /path/to/ElectronicStateBench/runs/eval/charge_dcd_accuracy_hn26.%j.log

set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=/path/to/shared/HDD_POOL/work/hyw/software/miniconda/install/envs/hamnew/bin/python
COMMON=(
  --ids-file "$ROOT/inference/manifests/test1999.ids"
  --template-dir /path/to/node-local/HCD_restart_density/full/charge3net_cubes
  --reference-root /path/to/node-local/HCD_C_restart/extracted
)

cd "$ROOT"
PYTHONUNBUFFERED=1 "$PY" inference/scripts/evaluate_restart_charge_accuracy.py "${COMMON[@]}" \
  --prediction-root /path/to/node-local/inference_outputs/charge3net_dcd_step200297_restart_double_test1997 \
  --out-dir runs/eval/charge3net_dcd_test1999_native &
pid_a=$!
PYTHONUNBUFFERED=1 "$PY" inference/scripts/evaluate_restart_charge_accuracy.py "${COMMON[@]}" \
  --prediction-root /path/to/node-local/inference_outputs/edengnn_dcd_paper_step297900_restart_double_test1997 \
  --out-dir runs/eval/edengnn_dcd_test1999_native &
pid_b=$!
wait "$pid_a" "$pid_b"
