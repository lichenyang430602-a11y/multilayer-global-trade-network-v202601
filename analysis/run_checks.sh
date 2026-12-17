#!/bin/bash
set -euo pipefail
export SRC="$PWD" GTN_ROOT="$PWD" GTN_RUN="$PWD/analysis" GTN_PYTHON="$(command -v python)"
export PHASE3="$GTN_RUN" NEW="$PWD/outputs/V202601" PYTHONPATH="$PWD:$GTN_RUN" SLURM_SUBMIT_DIR="$GTN_RUN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd analysis
mkdir runs input B
ln -s ../outputs .
ln -s ../gtn .
ln -s ../plot_style.py .
ln -s ../data .
ln -s ../metadata .
ln -s ../data/V202601/audit.json input_audit.json
for name in hs6_temporal_coverage temporal_block_null influence_benchmark influence_product_weights section_robustness_v2 import_section_robustness community_benchmark turnover windows review2010 economy_share_2010 flow_floor_2010 trade_weight_2010 jswalk_tv_2010 historical_units yoy_benchmark; do
    echo "Running $name"
    bash "$name.sh"
    touch "$name.ok"
done
python collect.py
export OPENBLAS_NUM_THREADS=8
python mechanism.py
for side in export import; do python initialisations.py "$side"; done
export OPENBLAS_NUM_THREADS=1
python gather.py
python influence_checks.py
python rebuild.py
python tables.py
python initialisation_plot.py
python figures.py
python m08.py
python s07.py
python ranks.py
python assemble.py
