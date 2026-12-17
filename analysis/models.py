"""Run via collect.py. Chapter-pair regressions."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("summary")
df = pd.read_csv(root / "pairs.csv", dtype={"chapter_a": str, "chapter_b": str})
keys = ["chapter_a", "chapter_b"]
m0 = ["participation_jaccard", "economy_share_cosine"]
m1 = m0 + ["bilateral_flow_cosine"]
assert set(df.side) == {"export", "import"}
assert np.isfinite(df[["js_similarity"] + m1]).all().all()

def fit(data, cols):
    y = data.js_similarity.to_numpy()
    X = np.column_stack([np.ones(len(y)), data[cols]])
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == X.shape[1]
    fitted = X @ beta
    resid = y - fitted
    sse = resid @ resid
    r2 = 1 - sse / np.sum((y - y.mean())**2)
    return beta, fitted, resid, sse, r2

summaries, coefficients, omissions, cases = [], [], [], []
for row, (side, part) in enumerate(df.groupby("side", sort=True)):
    g = part.copy()
    chapters = sorted(set(g.chapter_a) | set(g.chapter_b))
    assert len(chapters) == 96 and len(g) == 4560
    assert set(map(tuple, g[keys].to_numpy())) == set(combinations(chapters, 2))
    other = df[df.side != side][keys + ["economy_share_cosine"]]
    g = g.merge(other.rename(columns={"economy_share_cosine":"opposite_margin"}),
                on=keys, validate="one_to_one")
    for spec, base in [("own_margin",m0), ("both_margins",m0+["opposite_margin"])]:
        previous = None
        for model, cols in [("baseline",base), ("expanded",base+["bilateral_flow_cosine"])]:
            beta, fitted, resid, sse, r2 = fit(g, cols)
            rmse = np.sqrt(sse/len(g))
            summaries.append([side,spec,model,r2,rmse,
                              r2-previous[0] if previous else np.nan,
                              1-sse/previous[1] if previous else np.nan])
            for term, value in zip(["intercept"]+cols, beta):
                coefficients.append([side,spec,model,term,value])
            previous = (r2,sse)
            if spec == "own_margin":
                g[model+"_fit"] = fitted
                g[model+"_residual"] = resid
    for chapter in chapters:
        sub = g[(g.chapter_a!=chapter)&(g.chapter_b!=chapter)]
        base_r2 = fit(sub,m0)[-1]
        full_r2 = fit(sub,m1)[-1]
        omissions.append([side,chapter,len(sub),base_r2,full_r2,full_r2-base_r2])
    cases.append(g)
summary = pd.DataFrame(summaries,columns=["side","specification","model","R2","RMSE","delta_R2","partial_R2"])
summary.to_csv(root/"models.csv",index=False)
pd.DataFrame(coefficients,columns=["side","specification","model","term","coefficient"]).to_csv(root/"coefficients.csv",index=False)
jack = pd.DataFrame(omissions,columns=["side","omitted_chapter","pairs","baseline_R2","expanded_R2","delta_R2"])
jack.to_csv(root/"leave_one_chapter_out.csv",index=False)
pd.concat(cases).to_csv(root/"residuals.csv",index=False)
print(summary.to_string(index=False))
print(jack.groupby('side').delta_R2.agg(['min','max']))
for g in cases:
 print(g.side.iloc[0])
 for m in ['baseline','expanded']:
  col=m+'_residual'
  print(g.loc[[g[col].idxmin(),g[col].idxmax()],['chapter_a','chapter_b','js_similarity','baseline_fit','expanded_fit','bilateral_flow_cosine',col]].to_string(index=False))
 print(g.expanded_residual.abs().quantile([.5,.9]))
