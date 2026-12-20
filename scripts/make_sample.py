"""Write the small committed samples in data/sample (real M5 launches + synthetic fashion-style series)."""
import pandas as pd

from ffm.data import m5
from ffm.data.synthetic import make_synthetic_launches

meta, Y = m5.build_launch_table("data/raw", "data/processed")
dev, ev = m5.select_cohorts(meta, lifecycle_weeks=12, cutoff=130, n_dev=0, n_eval=40, seed=42)
rows = []
for i in ev:
    r = meta.iloc[i]
    rows.append({"series_id": r.series_id, "item_id": r.item_id, "store_id": r.store_id, "cat_id": r.cat_id,
                 **{f"w{k + 1}": int(Y[i, k]) for k in range(12)}})
pd.DataFrame(rows).to_csv("data/sample/m5_launch_sample.csv", index=False)
sm, sy = make_synthetic_launches(40, 12, seed=0)
pd.concat([sm[["series_id", "cat_id"]], pd.DataFrame(sy.astype(int), columns=[f"w{k + 1}" for k in range(12)])], axis=1) \
    .assign(synthetic=True).to_csv("data/sample/synthetic_fashion_sample.csv", index=False)
