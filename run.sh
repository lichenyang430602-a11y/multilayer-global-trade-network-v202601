#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "${1:-}" in
  input|all)
    test "$#" -eq 2 || { echo "Usage: bash run.sh $1 /path/to/BACI-directory" >&2; exit 2; }
    python build_v202601.py "$2"
    python prepare_metadata.py
    [[ $1 == all ]] || exit 0
    ;;
  core|analysis) ;;
  *) echo "Usage: bash run.sh {all DIR|input DIR|core|analysis}" >&2;exit 2 ;;
esac
if [[ $1 != analysis ]]; then
    for stage in check prepare temporal communities influence-product influence-chapter fitness figures; do
        python run.py "$stage"
    done
fi
if [[ $1 != core ]]; then
    bash analysis/run_checks.sh
fi
