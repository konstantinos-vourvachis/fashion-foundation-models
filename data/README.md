# Data

Nothing in `data/raw/` or `data/processed/` is committed (see `.gitignore`).

## What is used

| Dataset | Status | Licence | Use |
|---|---|---|---|
| **M5 Forecasting - Accuracy** (Walmart), Zenodo record [12636070](https://zenodo.org/records/12636070), mirror of the Kaggle data | **used** (downloaded + SHA-256-verified by `ffm data`) | CC-BY-4.0 | Retail new-product launches (FOODS / HOUSEHOLD / HOBBIES). *Not fashion.* |
| **VISUELLE 2.0** (Nuna Lie fast fashion) | **NOT used - blocked** | request-form gated | The authors distribute the data only after a form submission (<https://humaticslab.github.io/forecasting/visuelle>); the Hugging Face mirror answers HTTP 401. It cannot be downloaded legally and non-interactively, so no VISUELLE result exists in this repository. |
| Synthetic fashion-style lifecycles (`ffm.data.synthetic`) | used **only** for tests, CI and `make demo` | MIT (own code) | Clearly labelled synthetic; never reported as a benchmark result. |

Expected sha256 of `m5-forecasting-accuracy.zip`:
`0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5`

## How M5 is turned into "new products"
* weekly units = sum of the 7 days of each M5 `wm_yr_wk` (277 complete weeks; the trailing 2-day stub is dropped)
* an item-store pair **launches** in the first week it has a price in `sell_prices.csv`
* pairs priced in week 0 are left-censored (true launch unknown) and are not launches
* a launch-aligned series is its weekly sales from the launch week on; weeks before launch never enter any context
* eligibility looks only at launch date and available length - never at sales values (all-zero series are kept)

## If you have VISUELLE 2.0
Obtain it from the authors, convert to the same two objects (`launch_meta.parquet` with `series_id, item_id, cat_id, launch_idx, n_weeks`
and `launch_matrix.npy` of launch-aligned weekly units) and point `data.processed_dir` at them. VISUELLE series are 12 weeks long,
so only the `lifecycle12` group applies; `long56` needs >= 56 weeks.

## Sample data (`data/sample/`)
* `m5_launch_sample.csv` - 40 real M5 launch series (first 12 weeks), CC-BY-4.0 attribution: Makridakis et al., M5 competition.
* `synthetic_fashion_sample.csv` - 40 synthetic series (SYNTHETIC).
