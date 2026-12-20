#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src:$PWD/scripts"
umask 077
mkdir -p outputs/divide_conquer/{shared_cache,summary,audit,configs}
exec python -u scripts/divide_conquer/"${1:-suite}".py "${@:2}"
