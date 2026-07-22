#!/usr/bin/env bash
#SBATCH -J c3dcd_98050
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --array=0-9
#SBATCH -o logs/slurm-%A_%a.out
#SBATCH -e logs/slurm-%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1

ROOT=/path/to/remote-storage/work/convex_hull_nomag_spin1_H/test1999_h_vs_electrafi/charge3net_dcd_step98050_init_top10_debug_20260713
SAMPLES=(
  agm001191620 agm002168669 agm003157768 agm003241275 agm003242572
  agm003248991 agm005995705 agm011674113 agm015494310 agm019981313
)
NPROCS=(16 32 16 64 64 64 64 64 32 64)
SAMPLE=${SAMPLES[$SLURM_ARRAY_TASK_ID]}
NPROC=${NPROCS[$SLURM_ARRAY_TASK_ID]}
PARTITION=${PARTITION:-debug}
ABACUS_BIN=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para
ABACUSFLOW=/path/to/remote-storage/sf_box/abacusflow/abacus.py

source /path/to/remote-home/sf_install/miniconda3/etc/profile.d/conda.sh
conda activate dftflow

export MODULESHOME=/usr/share/modules
export MODULEPATH=/APP/u22/x86/modulepath/Compilers:/APP/u22/x86/modulepath/application
export MODULES_CMD=/usr/lib/x86_64-linux-gnu/modulecmd.tcl
ml() { module ml "$@"; }
module() { _module_raw "$@" 2>&1; }
_module_raw() { eval "$(/usr/bin/tclsh8.6 /usr/lib/x86_64-linux-gnu/modulecmd.tcl bash "$@")"; }
for mod in \
  intel/oneapi2023.2_noimpi \
  mpi/mpich/4.1.2-icc-oneapi2023.2-ch3-shared \
  hdf5/1.10.4-icc-oneapi2023.2-mpich-4.1.2-ch3; do
  module load "$mod"
done
export LD_LIBRARY_PATH=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/_deps/cnpy-build:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/elpa2024/lib:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/hdf5/lib:${LD_LIBRARY_PATH:-}

cd "${ROOT}/${SAMPLE}"
START_TIME=$(date +%s)
echo "[charge3net-dcd] sample=${SAMPLE} executable=${ABACUS_BIN} nproc=${NPROC} partition=${PARTITION} started=$(date '+%F %T')"
rm -rf OUT.Scf-Spinoff-H running.log status.txt error.txt converge.txt result.tsv
grep -n 'suffix\|init_chg\|read_file_dir\|mixing_type\|mixing_beta\|scf_thr\|scf_nmax' INPUT || true
ls -lh OUT.Scf-Spinoff/Scf-Spinoff-H-CHARGE-DENSITY.restart OUT.Scf-Spinoff/chg.cube

set +e
yhrun -N 1 -n "${NPROC}" -p "${PARTITION}" "${ABACUS_BIN}" > running.log 2>&1
rc=$?
set -e
python "${ABACUSFLOW}" errors --work_dir . || true
python "${ABACUSFLOW}" converge --work_dir . || true

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
GE_COUNT=$(grep -Ec '^ GE[0-9]+' running.log 2>/dev/null || true)
LAST_GE=$(grep -E '^ GE[0-9]+' running.log 2>/dev/null | tail -1 || true)
if grep -q '#SCF IS CONVERGED#' OUT.Scf-Spinoff-H/running_scf.log 2>/dev/null; then
  STATUS=success
elif [[ -s error.txt ]]; then
  STATUS=failed
else
  STATUS=unknown
fi
printf '%s\n' "$STATUS" > status.txt
printf 'id\tstatus\texit_code\tduration_s\tge_count\tlast_ge\n' > result.tsv
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$SAMPLE" "$STATUS" "$rc" "$DURATION" "$GE_COUNT" "$LAST_GE" >> result.tsv
echo "[charge3net-dcd] sample=${SAMPLE} status=${STATUS} rc=${rc} duration=${DURATION}s ge=${GE_COUNT} finished=$(date '+%F %T')"
exit 0
