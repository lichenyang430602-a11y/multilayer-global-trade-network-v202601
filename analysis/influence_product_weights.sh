#!/bin/bash
#SBATCH --job-name=gtn_inf_weights
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=inf-weights-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/influence_weights_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(os.environ["GTN_RUN"])
base = root / json.loads((root / "config_frozen.json").read_text())["out_dir"]
source = base / "influence/product"
meta = json.loads((base / "prepared/labels.json").read_text())
nodes = np.asarray(meta["nodes"], dtype=int)
products = np.asarray([f"{int(p):06d}" for p in meta["products"]])
years = meta["years"]
assert (len(set(nodes)), len(set(products))) == (len(nodes), len(products)) == (234, 5018)
assert years == list(range(1995, 2025))
labels = pd.read_csv(source / "tables/economy_labels.csv").set_index("econ_baci").loc[nodes, "label"].to_numpy()
panels, details, summaries, weights = [], [], [], []

for year in years:
    n, p = len(nodes), len(products)
    impact = np.empty((p, n, 2))
    trade = np.empty_like(impact)
    for a in range(0, p, 32):
        b = min(a + 32, p)
        path = source / "checkpoints" / str(year) / f"{a:05d}_{b:05d}.npz"
        with np.load(path, allow_pickle=False) as z:
            block = z["components"]
        assert block.shape == (b-a, n, 6), path
        impact[a:b] = block[:, :, :2]
        trade[a:b] = block[:, :, 4:6]
    for array in (impact, trade):
        assert np.isfinite(array).all() and array.min() >= 0
    with np.load(source / f"annual_{year}.npz", allow_pickle=False) as z:
        archived = z["scores"]
    volume = trade.sum(axis=1)
    np.testing.assert_allclose(volume[:, 0], volume[:, 1], rtol=1e-10, atol=1e-9)
    assert volume[:, 0].sum() > 0
    world = volume[:, 0] / volume[:, 0].sum()
    weights.append(pd.DataFrame(dict(year=year, hs6=products, world_weight=world)))
    for h, side in enumerate(("export", "import")):
        flows = trade[:, :, h]
        amounts = flows.sum(axis=0)
        active = amounts > 0
        own = np.divide(flows, amounts, out=np.zeros_like(flows), where=active)
        np.testing.assert_allclose(own.sum(axis=0), active.astype(float))
        contributions = own * impact[:, :, h]
        score = contributions.sum(axis=0)
        np.testing.assert_allclose(score, archived[:, 2*h], rtol=1e-9, atol=1e-13)
        error = np.max(np.abs(score - archived[:, 2*h]))
        world_score = world @ impact[:, :, h]
        df = pd.DataFrame(dict(year=year, side=side, econ_baci=nodes, label=labels,
                               side_trade=amounts, active=active, own_score=score, world_score=world_score))
        for scheme in ("own", "world"):
            df[scheme+"_rank"] = df[scheme+"_score"].where(active).rank(ascending=False, method="min")
        df["rank_change_world_minus_own"] = df.world_rank - df.own_rank
        for k in (1, 5):
            df[f"top{k}_impact_share"] = np.nan
            df[f"same_products_trade_share_{k}"] = np.nan
        for j in np.flatnonzero(score > 0):
            c = contributions[:, j]
            # Largest positive contributions first, ties resolved by ascending HS6.
            best = np.lexsort((products, -c))[:5]
            best = best[c[best] > 0]
            for k in (1, 5):
                idx = best[:k]
                df.loc[j, f"top{k}_impact_share"] = c[idx].sum() / score[j]
                df.loc[j, f"same_products_trade_share_{k}"] = own[idx, j].sum()
            for pos, a in enumerate(best, start=1):
                details.append((year, side, nodes[j], labels[j], pos, products[a],
                                impact[a,j,h], own[a,j], world[a], c[a], c[a]/score[j]))
        group = df.loc[active]
        assert len(group) >= 10
        def top10(col):
            return set(group.sort_values([col, "econ_baci"], ascending=[False, True]).econ_baci.iloc[:10])
        overlap = len(top10("own_score") & top10("world_score"))
        summaries.append(dict(year=year, side=side, active_economies=len(group),
                              positive_own_scores=int((score>0).sum()),
                              spearman=group.own_score.corr(group.world_score, method="spearman"),
                              top10_common=overlap, top10_overlap=overlap/10,
                              median_top1=group.top1_impact_share.median(),
                              median_top5=group.top5_impact_share.median(), max_archive_error=error))
        panels.append(df)
    print("Verified", year, flush=True)

panel = pd.concat(panels, ignore_index=True)
summary = pd.DataFrame(summaries)
top = pd.DataFrame(details, columns=["year","side","econ_baci","label","position","hs6","layer_impact",
                                      "own_trade_share","world_weight","own_contribution","share_of_own_score"])
panel.to_csv("economy_year.csv", index=False)
summary.to_csv("annual_summary.csv", index=False)
top.to_csv("top_products.csv", index=False)
pd.concat(weights).to_csv("world_product_weights.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharex=True, constrained_layout=True)
for side, g in summary.groupby("side"):
    for ax, col in zip(axes.flat, ["median_top1","median_top5","spearman","top10_overlap"]):
        ax.plot(g.year, g[col], label=side.capitalize())
for ax, title in zip(axes.flat, ["Median top-1 contribution share","Median top-5 contribution share",
                                 "Own vs global weights: Spearman","Top-10 overlap fraction"]):
    ax.set_title(title, fontsize=9)
    ax.set_ylim(-1.03 if ax is axes[1,0] else -0.03, 1.03)
axes[0,0].legend(frameon=False)
for ax in axes[1]:
    ax.set_xlabel("Year")
fig.savefig("product_weights.pdf")
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), constrained_layout=True)
for ax, side in zip(axes, ("export","import")):
    g = panel[(panel.year==2024) & (panel.side==side) & panel.active]
    g = g.sort_values(["own_score","econ_baci"], ascending=[False,True]).head(10)
    y = np.arange(len(g))
    ax.barh(y-0.18, g.top5_impact_share, height=.34, label="Influence share")
    ax.barh(y+0.18, g.same_products_trade_share_5, height=.34, label="Trade share")
    ax.set_yticks(y, g.label)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title(side.capitalize()+" baseline top 10")
    ax.set_xlabel("Share from the same top products")
axes[0].legend(fontsize=7, frameon=False)
fig.savefig("top_products_2024.pdf")
plt.close(fig)
out = Path("influence_product_weights_results.zip")
with ZipFile(out.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
    for name in ("annual_summary.csv","economy_year.csv","top_products.csv",
                 "world_product_weights.csv","product_weights.pdf","top_products_2024.pdf"):
        z.write(name)
out.with_suffix(".tmp").replace(out)
print("RESULT:", out.resolve())
PY
