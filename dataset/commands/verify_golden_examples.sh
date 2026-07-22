#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"

sha256sum -c data/manifests/SHA256SUMS

required=(
  output_HR0.npz
  output_SR.npz
  output_DM0.npz
  OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart
  OUT.Scf-Spinoff-H/STRU.cif
  OUT.Scf-Spinoff-H/chg.cube.header
  OUT.Scf-Spinoff-H/charge_grid.json
  provenance.json
)

count=0
for archive in data/examples/*.tar.gz; do
  material_id=$(basename "${archive}" .tar.gz)
  members=$(tar -tzf "${archive}")
  for member in "${required[@]}"; do
    grep -Fxq "${material_id}/${member}" <<<"${members}" || {
      echo "missing ${member} in ${archive}" >&2
      exit 1
    }
  done
  count=$((count + 1))
done

test "${count}" -eq 3
echo "validated ${count} aligned rhoHD-43K examples"
