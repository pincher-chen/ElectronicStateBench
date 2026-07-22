#!/usr/bin/env bash
#SBATCH --job-name=esb_scf_analysis
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=esb_scf_analysis-%j.out

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
: "${BENCHMARK_ROOT:?Set BENCHMARK_ROOT to scf_init_benchmark_1999}"
: "${REFERENCE_ROOT:?Set REFERENCE_ROOT to the paired SAD run root}"
OUTPUT_DIR=${OUTPUT_DIR:-${BENCHMARK_ROOT}/results/release}
PYTHON=${PYTHON:-python3}

"${PYTHON}" "${PROJECT_ROOT}/evaluation/scripts/analyze_scf_table4.py" \
  "${BENCHMARK_ROOT}" \
  --reference-root "${REFERENCE_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --cases \
    charge3net_dcd \
    charge3net_tcd \
    edengnn_dcd \
    electrafi_rho_direct \
    hamgnn_dm_delta_updated \
    hamgnn_dm_direct \
    hamgnn_h_direct \
    nextham_h_delta \
    oracle_density \
    oracle_dm \
    oracle_h
