#!/bin/bash
#SBATCH --job-name=turnover
#SBATCH --output=turnover-%j.log
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
set -euo pipefail
src="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$src"
mkdir -p runs
cd "$(mktemp -d "runs/turnover_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u "$src/turnover.py"
