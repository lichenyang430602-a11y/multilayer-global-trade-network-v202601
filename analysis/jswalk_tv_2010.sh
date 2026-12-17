#!/bin/bash
#SBATCH --job-name=gtn_tv_2010
#SBATCH --time=01:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=jswalk-tv-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/jswalk_tv_2010_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from itertools import combinations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gtn.core import row_distances, row_normalize
from gtn.data import chapter_tensor, load_year


def compare(profiles, codes, frozen, side):
    active = profiles.sum(axis=2) > 0
    records = []
    for i, j in combinations(range(len(codes)), 2):
        p, q = profiles[i], profiles[j]
        one = active[i] ^ active[j]
        both = active[i] & active[j]
        js = row_distances(p, q).mean()
        # Inactive rows receive the same penalty under both methods.
        tv_rows = np.abs(p - q).sum(axis=1) * 0.5
        tv_rows[one] = 1 / np.sqrt(2)
        records.append((side, codes[i], codes[j], both.sum(), one.sum(),
                        len(p) - np.count_nonzero(one | both), 1-js, 1-tv_rows.mean(),
                        frozen[i, j]))
    pairs = pd.DataFrame(records, columns=["side", "chapter_a", "chapter_b",
        "both_active", "one_active", "both_inactive", "js_similarity",
        "tv_similarity", "archived_js_similarity"])
    np.testing.assert_allclose(pairs.js_similarity, pairs.archived_js_similarity,
                               atol=1e-12, rtol=0)
    for metric in ["js", "tv"]:
        scores = pairs[metric + "_similarity"]
        assert np.isfinite(scores).all() and scores.between(-1e-12, 1+1e-12).all()
        pairs[metric + "_rank"] = scores.rank(ascending=False, method="average")

    neighbours = []
    for i, code in enumerate(codes):
        rows = pairs[(pairs.chapter_a == code) | (pairs.chapter_b == code)].copy()
        rows["other"] = np.where(rows.chapter_a == code, rows.chapter_b, rows.chapter_a)
        top = {}
        for metric in ["js", "tv"]:
            ordered = rows.sort_values([metric + "_similarity", "other"],
                                       ascending=[False, True])
            top[metric] = ordered.other.head(5).tolist()
        shared = len(set(top["js"]) & set(top["tv"]))
        neighbours.append((side, code, active[i].sum(), " ".join(top["js"]),
                           " ".join(top["tv"]), shared))
    nearby = pd.DataFrame(neighbours, columns=["side", "chapter", "active_economies",
                         "js_top5", "tv_top5", "shared_top5"])
    summary = dict(side=side, pairs=len(pairs), chapters=len(codes),
                   spearman=pairs.js_rank.corr(pairs.tv_rank),
                   mean_top5_overlap=nearby.shared_top5.mean()/5,
                   chapters_all_five=int((nearby.shared_top5 == 5).sum()),
                   chapters_none=int((nearby.shared_top5 == 0).sum()),
                   max_js_archive_error=(pairs.js_similarity-pairs.archived_js_similarity).abs().max())
    return pairs, nearby, summary


def save_results(results):
    pairs, neighbours, summaries = zip(*results)
    summary = pd.DataFrame(summaries)
    names = ["pairs.csv", "neighbours.csv", "summary.csv", "jswalk_tv_2010.pdf"]
    for frame, name in zip([pd.concat(pairs), pd.concat(neighbours), summary], names):
        frame.to_csv(name, index=False)
    fig, axes = plt.subplots(2, 2, figsize=(7, 6), constrained_layout=True,
                             sharex="row", sharey="row")
    for col, (data, near, stats) in enumerate(results):
        color = ["#256597", "#ae621f"][col]
        ax = axes[0, col]
        ax.plot([0, 1], [0, 1], color="0.65", lw=1, zorder=0)
        ax.scatter(data.js_similarity, data.tv_similarity, s=4, alpha=.23,
                   color=color, linewidths=0, rasterized=True)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="JS-Walk similarity",
               title=stats["side"].capitalize())
        ax.text(.04,.94, f"Spearman ρ = {stats['spearman']:.3f}", transform=ax.transAxes, va="top")
        counts = near.shared_top5.value_counts().reindex(range(6), fill_value=0)
        axes[1,col].bar(counts.index, counts.values,color=color)
        axes[1,col].set(xlabel="Shared neighbours in top five", xticks=range(6))
    axes[0,0].set_ylabel("Row-wise TV similarity")
    axes[1,0].set_ylabel("Number of chapters")
    fig.savefig(names[-1])
    plt.close(fig)
    output = Path("jswalk_tv_2010_results.zip")
    with ZipFile(output.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(name)
    output.with_suffix(".tmp").replace(output)
    print(summary.to_string(index=False))
    print("RESULT:", output.resolve(), flush=True)


run = Path(os.environ["GTN_RUN"])
cfg = json.loads((run/"config_frozen.json").read_text())
base = run/cfg["out_dir"]
prep = base/"prepared"
labels = json.loads((prep/"labels.json").read_text())
codes = [str(x).zfill(2) for x in labels["chapters"]]
weights = chapter_tensor(load_year(prep, 2010), labels)
assert cfg["snapshot_year"] == 2010 and cfg["self_trade"] == "keep"
assert weights.shape == (96,234,234) and len(codes) == len(set(codes)) == 96
results = []
for side in ["export", "import"]:
    p = row_normalize(weights if side == "export" else weights.transpose(0,2,1))
    frozen = np.load(base/"communities"/"official_chapters_2010"/f"S_chapter_{side}.npy")
    assert frozen.shape == (96,96)
    results.append(compare(p, codes, frozen, side))
    print(side, "verified 4560 pairs", flush=True)
save_results(results)
PY
