#!/usr/bin/env bash
set -euo pipefail

# Launch two resumable single-GPU DeepH-E3 inference shards through an active
# hn29 allocation.  Each worker exports both standard DeepH-E3 HDF5 blocks and
# ABACUS-readable, Hermitian-projected hrs1_nao.csr files.

JOBID="${1:-${JOBID:-}}"
NGPU="${2:-2}"
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY="${PY:-python}"
MODEL_DIR="${MODEL_DIR:-${ROOT}/models/deephe3_h_direct/frozen_model}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/deephe3_h_direct.pkl}"
PROCESSED_ROOT="${PROCESSED_ROOT:?set PROCESSED_ROOT to the DeepH-E3 processed data root}"
IDS_FILE="${IDS_FILE:-${ROOT}/inference/manifests/test1999.ids}"
RUN_NAME="${RUN_NAME:-deephe3_h_direct_epoch027_test1999}"
H5_ROOT="${ROOT}/inference/outputs/${RUN_NAME}_h5"
CSR_ROOT="${ROOT}/inference/outputs/${RUN_NAME}"
SPLIT_DIR="${ROOT}/inference/manifests/splits_${RUN_NAME}_${NGPU}"
LOG_DIR="${ROOT}/inference/logs/${RUN_NAME}"
MASTER_LOG="${LOG_DIR}/master.log"
TMUX_SESSION="${RUN_NAME}_job${JOBID}"

mkdir -p "${H5_ROOT}" "${CSR_ROOT}" "${SPLIT_DIR}" "${LOG_DIR}"

"${PY}" - "${IDS_FILE}" "${SPLIT_DIR}" "${NGPU}" <<'PY'
from pathlib import Path
import sys

ids = [line.strip() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
out_dir = Path(sys.argv[2])
shards = int(sys.argv[3])
if len(ids) != len(set(ids)):
    raise SystemExit("IDs file contains duplicates")
for index in range(shards):
    selected = ids[index::shards]
    (out_dir / f"ids.{index:02d}-of-{shards:02d}.txt").write_text(
        "\n".join(selected) + ("\n" if selected else "")
    )
print(f"split {len(ids)} IDs into {shards} shards under {out_dir}")
PY

cat >"${LOG_DIR}/worker.sh" <<'WORKER'
#!/usr/bin/env bash
set -uo pipefail

index="${SLURM_LOCALID}"
shard="${SPLIT_DIR}/ids.$(printf '%02d' "${index}")-of-$(printf '%02d' "${NGPU}").txt"
log="${LOG_DIR}/worker$(printf '%02d' "${index}")-of-$(printf '%02d' "${NGPU}").log"
infer_progress="${LOG_DIR}/inference_worker$(printf '%02d' "${index}").csv"
export_progress="${LOG_DIR}/export_worker$(printf '%02d' "${index}").csv"

exec >"${log}" 2>&1
echo "start=$(date --iso-8601=seconds) host=$(hostname) localid=${SLURM_LOCALID} cuda=${CUDA_VISIBLE_DEVICES:-none}"
echo "shard=${shard} samples=$(wc -l < "${shard}")"

"${PY}" "${ROOT}/inference/scripts/deephe3_stream_infer.py" \
  --model-dir "${MODEL_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --processed-root "${PROCESSED_ROOT}" \
  --ids-file "${shard}" \
  --out-dir "${H5_ROOT}" \
  --progress-csv "${infer_progress}" \
  --device cuda:0 \
  --continue-on-error
infer_rc=$?

"${PY}" "${ROOT}/inference/scripts/export_deephe3_h_csr.py" \
  --ids-file "${shard}" \
  --prediction-root "${H5_ROOT}" \
  --processed-root "${PROCESSED_ROOT}" \
  --out-dir "${CSR_ROOT}" \
  --progress-csv "${export_progress}" \
  --continue-on-error
export_rc=$?

echo "end=$(date --iso-8601=seconds) inference_rc=${infer_rc} export_rc=${export_rc}"
if (( infer_rc != 0 || export_rc != 0 )); then
  exit 2
fi
WORKER
chmod +x "${LOG_DIR}/worker.sh"

if [[ -z "${JOBID}" ]]; then
  echo "usage: PROCESSED_ROOT=/path/to/data $0 JOBID [NGPU]" >&2
  exit 2
fi

export ROOT PY MODEL_DIR CHECKPOINT PROCESSED_ROOT IDS_FILE RUN_NAME H5_ROOT CSR_ROOT SPLIT_DIR LOG_DIR NGPU
echo "launching job=${JOBID} tasks=${NGPU} run=${RUN_NAME}"
if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${TMUX_SESSION}" >&2
  exit 3
fi
tmux new-session -d -s "${TMUX_SESSION}" \
  "srun --jobid='${JOBID}' --overlap --nodes=1 --ntasks='${NGPU}' \
  --cpus-per-task='$((28 / NGPU))' --gpus-per-task=1 --gpu-bind=single:1 \
  --export=ALL '${LOG_DIR}/worker.sh' >'${MASTER_LOG}' 2>&1"

echo "tmux_session=${TMUX_SESSION}"
echo "master_log=${MASTER_LOG}"
echo "h5_root=${H5_ROOT}"
echo "csr_root=${CSR_ROOT}"
