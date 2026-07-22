#!/usr/bin/env bash
#SBATCH -J nextham_dh235600
#SBATCH -p deimos
#SBATCH -N 1
#SBATCH -n 64
#SBATCH -t 00:40:00
#SBATCH --array=0-9%4
#SBATCH -o logs/nextham_dh235600_%A_%a.out
#SBATCH -e logs/nextham_dh235600_%A_%a.err

set -euo pipefail

IDS=(
  agm003157768
  agm001191620
  agm011674113
  agm015494310
  agm019981313
  agm005995705
  agm003241275
  agm003242572
  agm003248991
  agm002168669
)

ID="${IDS[$SLURM_ARRAY_TASK_ID]}"
BASE_ROOT=/path/to/remote-storage/work/convex_hull_nomag_spin1_H/non_magnetic
TEST_ROOT=/path/to/remote-storage/work/convex_hull_nomag_spin1_H/test1999_h_vs_electrafi
EVAL_ROOT=$TEST_ROOT/nextham_delta_h_step235600_top10_20260710
CSR_ROOT=$EVAL_ROOT/csr
WORK_ROOT=$EVAL_ROOT/runs
ABACUS_BIN=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para
ABACUSFLOW=/path/to/remote-storage/sf_box/abacusflow/abacus.py

SRC_DIR="$BASE_ROOT/$ID"
DST_DIR="$WORK_ROOT/$ID"
SRC_SCRIPT="$SRC_DIR/${ID}_single.sh"
CSR_FILE="$CSR_ROOT/$ID/hrs1_nao.csr"

echo "[nextham-delta-h] start=$(date -Is) id=$ID host=$(hostname) task=${SLURM_ARRAY_TASK_ID}"
test -d "$SRC_DIR"
test -s "$CSR_FILE"
mkdir -p "$WORK_ROOT" "$EVAL_ROOT/logs"
rm -rf "$DST_DIR"
mkdir -p "$DST_DIR"
cp -a "$SRC_DIR/INPUT" "$SRC_DIR/KPT" "$SRC_DIR/STRU" "$SRC_DIR/structure.mcif" "$DST_DIR"/

NPROC=$(grep -m1 'Resources:' "$SRC_SCRIPT" | sed -E 's/.* ([0-9]+) processes.*/\1/' || true)
KVAL=$(grep -o -- '--kval [0-9.]*' "$SRC_SCRIPT" | head -1 | awk '{print $2}' || true)
NPROC=${NPROC:-64}
KVAL=${KVAL:-0.02}

export OMP_NUM_THREADS=1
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
export LD_LIBRARY_PATH=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/_deps/cnpy-build:/path/to/remote-storage/sf_box/abacus-develop-LTSv3.10.1/elpa2024/lib:/path/to/remote-storage/sf_box/abacus-develop-LTSv3.10.1/hdf5/lib:${LD_LIBRARY_PATH:-}

cd "$DST_DIR"
START_TIME=$(date +%s)
python "$ABACUSFLOW" generate --work_dir . --stage Scf-Spinoff-H --stru_file "$DST_DIR/structure.mcif" --kval "$KVAL" --spin 1

python - <<'PY'
from pathlib import Path

path = Path("INPUT")
lines = path.read_text().splitlines()
out = []
seen = set()
for line in lines:
    key = line.split()[0] if line.split() else ""
    if key == "init_chg":
        out.append("init_chg            hr")
        seen.add(key)
    elif key == "read_file_dir":
        out.append("read_file_dir       ./OUT.Scf-Spinoff-H")
        seen.add(key)
    else:
        out.append(line)
if "init_chg" not in seen:
    out.append("init_chg            hr")
if "read_file_dir" not in seen:
    out.append("read_file_dir       ./OUT.Scf-Spinoff-H")
path.write_text("\n".join(out) + "\n")
PY

mkdir -p OUT.Scf-Spinoff-H
cp "$CSR_FILE" OUT.Scf-Spinoff-H/hrs1_nao.csr
echo "[nextham-delta-h] executable=$ABACUS_BIN nproc=$NPROC kval=$KVAL"
grep -n 'suffix\|init_chg\|read_file_dir\|mixing_type\|mixing_beta\|scf_thr\|scf_nmax' INPUT || true

set +e
yhrun -N 1 -n "$NPROC" -p deimos "$ABACUS_BIN" > running.log 2>&1
RUN_EXIT=$?
set -e
python "$ABACUSFLOW" errors --work_dir . || true
python "$ABACUSFLOW" converge --work_dir . || true

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
# The compact ``GE`` iteration table is written to redirected stdout.  The
# OUT.ABACUS log contains detailed diagnostics but not these table rows.
SCF_LOG=running.log
GE_COUNT=$(grep -Ec '^ GE[0-9]+' "$SCF_LOG" 2>/dev/null || true)
LAST_GE=$(grep -E '^ GE[0-9]+' "$SCF_LOG" 2>/dev/null | tail -1 || true)
if [[ $RUN_EXIT -eq 0 && $GE_COUNT -gt 0 ]]; then
  STATUS=completed
else
  STATUS=failed
fi
printf '%s\n' "$STATUS" > status.txt
printf 'id\tstatus\texit_code\tduration_s\tge_count\tlast_ge\n' > result.tsv
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$ID" "$STATUS" "$RUN_EXIT" "$DURATION" "$GE_COUNT" "$LAST_GE" >> result.tsv
echo "[nextham-delta-h] end=$(date -Is) status=$STATUS exit=$RUN_EXIT duration_s=$DURATION ge=$GE_COUNT last=$LAST_GE"
exit "$RUN_EXIT"
