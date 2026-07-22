#!/usr/bin/env bash
#SBATCH -J dminit_new404999
#SBATCH -p deimos
#SBATCH -N 1
#SBATCH -n 64
#SBATCH -t 00:30:00
#SBATCH --array=0-9%4
#SBATCH -o logs/hamgnn_dm_new404999_%A_%a.out
#SBATCH -e logs/hamgnn_dm_new404999_%A_%a.err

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
WORK_ROOT=$TEST_ROOT/hamgnn_dm_init_top10_fixed_step404999_newloss_nativeR_20260707
CSR_ROOT=$TEST_ROOT/hamgnn_dm_init_top10_abacus_csr_fixed_step404999_newloss_nativeR_20260707
ABACUS_BIN=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para
ABACUSFLOW=/path/to/remote-storage/sf_box/abacusflow/abacus.py

SRC_DIR="$BASE_ROOT/$ID"
DST_DIR="$WORK_ROOT/$ID"
SRC_SCRIPT="$SRC_DIR/${ID}_single.sh"
CSR_FILE="$CSR_ROOT/$ID/dmrs1_nao.csr"

echo "[dminit-new] start $(date) id=$ID host=$(hostname) array=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none}"

if [[ ! -d "$SRC_DIR" ]]; then
  echo "[dminit-new][ERROR] missing source dir: $SRC_DIR" >&2
  exit 2
fi
if [[ ! -s "$CSR_FILE" ]]; then
  echo "[dminit-new][ERROR] missing CSR: $CSR_FILE" >&2
  exit 3
fi

mkdir -p "$WORK_ROOT" "$WORK_ROOT/logs"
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

for mod in intel/oneapi2023.2_noimpi mpi/mpich/4.1.2-icc-oneapi2023.2-ch3-shared hdf5/1.10.4-icc-oneapi2023.2-mpich-4.1.2-ch3; do
  module load "$mod"
done

export LD_LIBRARY_PATH=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/_deps/cnpy-build:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/elpa2024/lib:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/hdf5/lib:${LD_LIBRARY_PATH:-}

cd "$DST_DIR"
START_TIME=$(date +%s)

python "$ABACUSFLOW" generate --work_dir "." --stage Scf-Spinoff --stru_file "$DST_DIR/structure.mcif" --kval "$KVAL" --spin 1

python - <<'PY'
from pathlib import Path

path = Path("INPUT")
lines = path.read_text().splitlines()
out = []
seen_init = False
seen_read = False
for line in lines:
    key = line.split()[0] if line.split() else ""
    if key == "init_chg":
        out.append("init_chg            dm")
        seen_init = True
    elif key == "read_file_dir":
        out.append("read_file_dir       ./OUT.Scf-Spinoff")
        seen_read = True
    else:
        out.append(line)
if not seen_init:
    out.append("init_chg            dm")
if not seen_read:
    out.append("read_file_dir       ./OUT.Scf-Spinoff")
path.write_text("\n".join(out) + "\n")
PY

mkdir -p OUT.Scf-Spinoff
cp "$CSR_FILE" OUT.Scf-Spinoff/dmrs1_nao.csr

echo "[dminit-new] INPUT init/read settings:"
grep -n 'suffix\|init_chg\|read_file_dir\|mixing_type\|mixing_beta\|scf_thr\|scf_nmax' INPUT || true
echo "[dminit-new] nproc=$NPROC kval=$KVAL csr=$(du -h OUT.Scf-Spinoff/dmrs1_nao.csr | awk '{print $1}')"

yhrun -N 1 -n "$NPROC" -p deimos "$ABACUS_BIN" > running.log 2>&1
RUN_EXIT=$?

python "$ABACUSFLOW" errors --work_dir "." || true
python "$ABACUSFLOW" converge --work_dir "." || true

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
echo "[dminit-new] duration_s=$DURATION run_exit=$RUN_EXIT"

if grep -q "#SCF IS CONVERGED#" OUT.Scf-Spinoff/running_scf.log 2>/dev/null; then
  echo "success" > status.txt
  echo "[dminit-new] CONVERGED"
elif [[ -f error.txt ]]; then
  echo "failed" > status.txt
  echo "[dminit-new] FAILED"
  cat error.txt
else
  echo "unknown" > status.txt
  echo "[dminit-new] UNKNOWN"
fi

echo "[dminit-new] end $(date) id=$ID"
exit "$RUN_EXIT"
