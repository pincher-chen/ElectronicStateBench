#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

clone_at() {
  local url=$1 revision=$2 destination=$3 patch=$4
  if [[ ! -d "${destination}/.git" ]]; then
    git clone "${url}" "${destination}"
  fi
  git -C "${destination}" fetch --tags origin
  git -C "${destination}" checkout --detach "${revision}"
  if git -C "${destination}" apply --reverse --check "${patch}" 2>/dev/null; then
    printf 'Patch already applied: %s\n' "${patch}"
  else
    git -C "${destination}" apply --check "${patch}"
    git -C "${destination}" apply "${patch}"
  fi
}

clone_at \
  https://github.com/Jotels/ELECTRAFI.git \
  5c422ddb5851663e6f60be4e6bef9a7916011faf \
  "${ROOT}/third_party/ELECTRAFI" \
  "${ROOT}/patches/electrafi-rhohd43k.patch"

clone_at \
  https://github.com/Xiaoxun-Gong/DeepH-E3.git \
  036bf95b996052ef778c5c38e3c54c2ac0e2b591 \
  "${ROOT}/third_party/DeepH-E3" \
  "${ROOT}/patches/deephe3-rhohd43k.patch"
