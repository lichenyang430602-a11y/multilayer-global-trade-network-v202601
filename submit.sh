#!/usr/bin/env bash
# Submit from a clean checkout after activating the environment.
set -euo pipefail
cd "$(dirname "$0")"
test "$#" -eq 1 || { echo 'Supply the absolute path to the BACI directory.' >&2; exit 2; }
raw=$(realpath "$1")
test -d "$raw"
test ! -e data/V202601 && test ! -e analysis/runs || { echo 'Use a clean checkout for a new run.' >&2; exit 1; }
export GTN_N_JOBS="${GTN_N_JOBS:-16}"
for stage in input core analysis; do
    case $stage in
       input) cpu=2; mem=24G; hours=04:00:00;;
       core) cpu="$GTN_N_JOBS"; mem=160G; hours=48:00:00;;
       analysis) cpu="$GTN_N_JOBS"; mem=96G; hours=24:00:00;;
    esac
    printf -v command 'bash run.sh %q %q' "$stage" "$raw"
    job=$(sbatch --export=ALL --parsable --job-name="GTN_$stage" --cpus-per-task="$cpu" \
      --mem="$mem" --time="$hours" --output="$stage-%j.log" \
      ${dependency:+"$dependency"} --wrap="$command")
    job=${job%%;*}
    echo "$stage $job"
    dependency="--dependency=afterok:$job"
done
