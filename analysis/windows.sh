#!/bin/bash
#SBATCH --job-name=windows
#SBATCH --output=windows-%j.log
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=72:00:00
set -euo pipefail
src="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$src"
mkdir -p runs
cd "$(mktemp -d "runs/windows_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u "$src/windows.py"
