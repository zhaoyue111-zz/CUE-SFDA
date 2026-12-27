#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 DWI_Split_Insert|DWI_Split_Swap [physical_gpu]" >&2
    exit 2
fi
group="$1"
gpu="${2:-0}"
case "${group}" in
    DWI_Split_Insert|DWI_Split_Swap) ;;
    *) echo "unsupported group: ${group}" >&2; exit 2 ;;
esac

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_empty_insert.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_empty_insert_20261227}"
LAB_DIR="${RUN_ROOT}/experiments/${group}/attempt-001"
mkdir -p -- "${LAB_DIR}/logs"
exec env CUDA_VISIBLE_DEVICES="${gpu}" python "${ROOT}/scripts/voxtell_dual/train_group.py" \
    --config "${CONFIG}" --group "${group}" --lab-dir "${LAB_DIR}"
