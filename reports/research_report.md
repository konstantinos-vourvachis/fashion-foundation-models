# Do time-series foundation models help when a new product has only 2–8 weeks of history?

*A benchmark on M5 retail launches (not fashion). Every number below is read from the CSV/JSON files next to this report; nothing was typed in from memory of a run.*

## 0. Read this first

* **This is not a fashion benchmark.** VISUELLE 2.0 (the fashion dataset the study was designed around) is distributed through a request form and its Hugging Face mirror answers HTTP 401. It could not be obtained legally and non-interactively, so there is **no VISUELLE result here**. The real data used is **M5 (Walmart; FOODS / HOUSEHOLD / HOBBIES)**, treated as "new product launches" (§2). Fashion has stronger seasonality, markdown-driven demand and short fixed lifecycles; M5 weekly store-item sales are smooth, intermittent or both. Findings may not transfer.
* **Zero-shot is not zero-history.** All foundation models (FMs) were run zero-shot (frozen weights, no gradient step) but still need observed sales as input. A true zero-history cold start (context = 0) is run as experiment **Z0**; only a category-lifecycle curve can forecast it, and it is *worse than forecasting zero* (WAPE 1.07 at n=500). No FM here can do Z0.
* **Headline finding (n=500):** with 2–8 weeks of history, none of the eight FMs beat pooled LightGBM/LSTM/N-BEATS trained on earlier launches, and none beat a 4-week moving average by a margin that survives multiple-comparison correction. FMs only become the nominal best at 52 weeks of history, with gaps of 4–8 % WAPE that are within or just at the edge of sampling noise (§5.3).
* The point-estimate leaderboard at n=100 is **dominated by one product** (a single FOODS item-store series is 34–40 % of target demand). Rankings at n=100 are unstable; I therefore base conclusions on the n=500 run and show n=100 only because latency/memory probes and worked examples use it.

## 1. Question

Do pretrained time-series foundation models forecast the first 4 weeks after a point in a product's life better than statistical, machine-learning and deep-learning models when only 2 / 4 / 8 weeks of sales exist — and is any gain worth the compute? Secondary: how does the answer change with 13 / 26 / 52 weeks of history?

## 2. Data and cohorts

| | |
|---|---|
| Source | M5 Forecasting – Accuracy, Zenodo record 12636070, CC-BY-4.0, zip SHA-256 `0349ba38…25dd12f5` (verified by `ffm data`) |
| Weekly aggregation | sum of the 7 daily values per `wm_yr_wk`; 277 complete weeks (2-day stub dropped) |
| "Launch" | first week an item-store pair has a price in `sell_prices.csv`; pairs priced in week 0 are left-censored and excluded → 19,558 launch series |
| Eligibility | launch date and length only; **never** sales values (all-zero series are kept, 1–24 % of evaluation contexts depending on context length) |
| Dev cohort | launches with launch+W ≤ week 130: 5,000 series (1,000 held out to choose the "dev-selected baseline") |
| Evaluation cohort | launches ≥ week 130, deterministic SHA-256 rank sample, nested: **n=100** (92 items, FOODS 46 / HOUSEHOLD 34 / HOBBIES 20) and **n=500** (350 items, 257 / 167 / 76) |
| Groups | `lifecycle12` (W=12; contexts 0/2/4/8) and `long56` (W=56; contexts 2/4/8/13/26/52, all forecasting weeks 53–56) |

Pooled models only ever see dev-cohort windows that ended before the evaluation cohort starts. FMs see nothing but the context. Because the 100/500 series come from only 92/350 items across 10 stores, series are correlated; **all intervals are item-cluster bootstraps** (B=5000, seed 42), shared across models so comparisons are paired.

## 3. Models actually executed

Real, pinned revisions (see `run_manifest.json`), CPU only, 4 threads. 228 work units per run; 0 failed units for every model; the only non-OK cells are "not applicable" (history shorter than a model's minimum — never padded).

| Family | Models | Min. history |
|---|---|---|
| Baselines | last value, historical mean, moving average (4), seasonal naive (season 52), category lifecycle curve | 1 (seasonal naive 52; lifecycle curve 0) |
| Statistical | ETS (AutoETS), ARIMA (AutoARIMA), Croston-SBA — statsforecast 2.1.1 | 7 / 8 / 2 (measured) |
| ML | LightGBM direct multi-horizon on lag windows, one model per context length | 2 |
| Deep (pooled, trained on dev launches) | LSTM (hidden 32), N-BEATS-generic (4×128) | 2 |
| **Foundation, zero-shot** | Chronos-Bolt tiny / small / base; Chronos-T5-small; **Chronos-2**; **Chronos-3 small / base**; **TimesFM 2.5 (200M)** | 1 |

**Not run, and why:** TimeGPT (paid API, no authorised key); TimesFM 2.0-500M (downloaded, but the pinned `timesfm` 3.x package only exposes the 2.5 architecture — no substitution was made); TimesFM 3.0 (Google "TimesFM Non-Commercial" licence, which would rule it out for the commercial question being asked; API unverified, so not run); Chronos-3 tiny/mini/large (cost/time; small and base bracket the family). *Chronos-3 was released after the first design of this study and was added late; TimesFM 3.0 is newer than the TimesFM 2.5 used here.*

Point forecast: FMs use the median (q0.5); statistical models the mean; all outputs clipped at 0 and quantiles forced monotone. Pooled models train on L1 loss with targets scaled by 1+mean(context). Cohort/seed/config hashes key the resumable cache, so a rerun reproduces rather than recomputes.

## 4. Training-data overlap (assessed, not resolved)

* Chronos-3's published `TRAINING_DATA.md` lists its sources (GiftEvalPretrain, `autogluon/chronos_datasets`, Dingdong FreshRetailNet-50K, Wikimedia, …); a string search for "M5" / "Walmart" finds nothing. It states benchmarks used for fev-bench and TIME were removed.
* For Chronos-Bolt/T5/2 and TimesFM 2.5 the cards cite GiftEvalPretrain / Chronos training corpora and synthetic data. I could not verify from the cards alone whether any M5 series are inside those corpora.
* Direction of bias if overlap exists: FMs would look *better* than they are. They are not winning at short context anyway, so the negative result is, if anything, conservative; the 52-week FM advantage could be inflated by an unknown amount.

## 5. Results

All WAPE values are demand-weighted (Σ|error| / Σ actual). `reports/model_leaderboard.csv` has MAE, RMSE, median AE, bias, per-horizon WAPE, coverage, quantile loss and rank columns; `reports/extended/…` is the n=500 version.

### 5.1 Short history (2/4/8 weeks), n=500

| WAPE | A (2 wk) | B (4 wk) | C (8 wk) | F2 (2 wk, origin 8) | F4 (4 wk, origin 8) |
|---|---|---|---|---|---|
| last value | 0.621 | 0.533 | 0.501 | 0.501 | 0.501 |
| moving average (4) | 0.647 | 0.560 | 0.473 | 0.455 | 0.473 |
| LightGBM (pooled) | **0.609** | 0.522 | 0.438 | **0.451** | 0.440 |
| LSTM (pooled) | 0.616 | **0.507** | **0.436** | **0.449** | 0.439 |
| N-BEATS (pooled) | 0.617 | 0.510 | 0.444 | 0.451 | **0.438** |
| Chronos-Bolt small | 0.634 | 0.529 | 0.472 | 0.493 | 0.491 |
| Chronos-2 | 0.622 | 0.533 | 0.476 | 0.493 | 0.498 |
| Chronos-3 small | 0.624 | 0.549 | 0.488 | 0.492 | 0.498 |
| Chronos-3 base | 0.627 | 0.554 | 0.508 | 0.497 | 0.511 |
| TimesFM 2.5 | 0.620 | 0.525 | 0.473 | 0.464 | 0.468 |
| Chronos-T5 small | 0.741 | 0.528 | 0.515 | 0.472 | 0.472 |

* Best FM vs best non-FM: A 0.620 vs 0.609, B 0.525 vs 0.507, C 0.472 vs 0.436. **No FM is ahead in any short-history experiment.**
* At A (2 weeks) everything except Croston-SBA and Chronos-T5 sits between 0.61 and 0.65: differences are noise-level (cluster CIs ±0.06). Last-value is the best "no model" option.
* Significance (item-cluster bootstrap CI excludes 0 **and** Holm p < 0.05 within experiment; "global" = Holm over all 528 comparisons): at C, LightGBM beats Chronos-3 base (ΔMAE 0.517 [0.166, 0.999], global p = 0.035) and Chronos-T5 (0.566 [0.102, 1.266], global p = 0.031); at F2 and F4, LightGBM beats **every Chronos model** (global p ≤ 0.009; TimesFM is the one FM it does not significantly beat there); the FM family is also significantly worse than the dev-selected baseline at F2. No FM is significantly better than the dev-selected baseline (4-wk moving average) in any short-history experiment.
* The only "FM beats a reference" findings at short context are against **last value** (e.g. Chronos-Bolt tiny at C, ΔMAE −0.19 [−0.33, −0.04], global p = 0.011; TimesFM at F2). Last value is the weakest reasonable reference; pooled models beat it by more (−0.42 to −0.48 MAE).
* **Why pooled models win here:** they were trained on 80,000 in-domain launch windows from the same stores and categories — they learn the launch shape (ramp, plateau, intermittency, scale vs. context mean). That is a data advantage a zero-shot FM does not have. It is the realistic comparison for a retailer that has *any* history of past launches; it would not hold for a retailer with none.

### 5.2 Zero-history (Z0)

Only the category-lifecycle curve can run (every other model requires ≥ 1 observation and is reported "not applicable", not padded). WAPE 1.020 (n=100) / 1.074 (n=500): **worse than predicting zero**. The lifecycle curve is also dominated at every context length ≥ 2. Z0 is *unsolved by anything in this study*; it needs attribute/image/price-based models of the VISUELLE kind, which could not be tested.

### 5.3 Long history (n=500, targets weeks 53–56)

| WAPE | 2 | 4 | 8 | 13 | 26 | 52 |
|---|---|---|---|---|---|---|
| last value | 0.469 | 0.469 | 0.469 | 0.469 | 0.469 | 0.469 |
| moving average (4) | 0.444 | 0.429 | 0.429 | 0.429 | 0.429 | 0.429 |
| ETS | – | – | 0.439 | 0.434 | 0.439 | 0.433 |
| ARIMA | – | – | 0.446 | 0.428 | 0.448 | 0.440 |
| LightGBM | 0.431 | 0.421 | 0.414 | 0.416 | 0.414 | 0.415 |
| LSTM | 0.437 | 0.426 | 0.410 | 0.419 | 0.416 | 0.422 |
| N-BEATS | 0.431 | 0.422 | 0.414 | 0.416 | 0.417 | 0.475 |
| Chronos-Bolt small | 0.456 | 0.458 | 0.424 | 0.416 | 0.425 | 0.416 |
| Chronos-2 | 0.458 | 0.465 | 0.429 | 0.420 | 0.418 | 0.410 |
| Chronos-3 small | 0.464 | 0.472 | 0.448 | 0.427 | 0.416 | **0.398** |
| Chronos-3 base | 0.466 | 0.481 | 0.453 | 0.435 | 0.421 | 0.401 |
| TimesFM 2.5 | 0.445 | 0.438 | 0.426 | 0.425 | 0.419 | 0.405 |
| Chronos-T5 small | 0.456 | 0.452 | 0.425 | 0.427 | 0.436 | 0.445 |

(`seasonal_naive` at 52 weeks: 0.803 — significantly worse than everything; M5 weekly launch series have no usable annual seasonality at one year of history.)

* FMs improve monotonically-ish with context (Chronos-3 small 0.464 → 0.398); statistical/pooled models are flat after 8–13 weeks. At 52 weeks the four newest FMs are nominally ranked 1–4 by WAPE.
* **Magnitude:** Chronos-3 small vs 4-wk moving average −7 % WAPE; vs LightGBM −4 %; vs ETS −8 %.
* **Significance:** Chronos-3 small/base beat the dev-selected baseline (4-wk MA) even under global correction (Chronos-3 small: ΔMAE −0.220 [−0.305, −0.132]; Holm p < 0.001 both within-experiment and global). TimesFM (−0.173 [−0.272, −0.074]) and Chronos-2 (−0.136 [−0.252, −0.018]) beat it only under within-experiment correction (global p = 0.17 and 1.0). All four beat last value (global p ≤ 0.018 for TimesFM/Chronos-3; Chronos-2 global p = 0.21). Chronos-3 small vs **LightGBM**: ΔMAE −0.116 [−0.201, −0.042], within-experiment Holm p = 0.013 but **global Holm p = 0.42 — not significant** under the stricter correction. Chronos-2 vs MA4: local only. So the defensible statement is: *FMs with ≥ 26 weeks of history reliably beat naive baselines and are plausibly, not demonstrably, better than a pooled LightGBM.*
* At n=100 the same ordering holds (Chronos-3 small 0.309, Chronos-3 base 0.311, TimesFM 0.314 … ETS 0.330) but the CIs span ±0.1 WAPE.
* With only 4 weeks of context at origin 52 (LH4), LightGBM significantly beats every Chronos model (global p ≤ 0.037); at LH2 it beats Chronos-Bolt small and Chronos-T5 — the same pattern as §5.1 on a different cohort.

### 5.4 Robustness: the one-product problem

At n=100, `FOODS_3_282_CA_3` is 34–40 % of target demand (see `top1_share_of_demand`). Excluding it at C: LSTM 0.469, N-BEATS 0.473, LightGBM 0.475, TimesFM 0.477, MA4 0.507, Chronos-2 0.523, last value 0.589 — the ranking of FMs vs MA4 changes sign. At B, TimesFM/Chronos-2 are nominal #1–2 by WAPE but #12–13 without that product. At n=500 the top product is 8–11 % of demand and the ranking is far more stable. **Do not read model rankings off the n=100 table.**

### 5.5 Calibration

80 % interval coverage at C (n=500): Chronos-Bolt small 0.91, Chronos-2 0.89, Chronos-3 small 0.86, TimesFM 0.80; Chronos-T5-small is badly under-covering (0.26–0.56 depending on experiment). At A, Chronos-3 covers only 0.56–0.60. Interval *width* is not a quality measure on its own; see `quantile_loss`/`width_80` columns.

## 6. Cost

Fresh process per (model, context); 100 batch-1 calls (median / p95) + 10 batch-32 calls (amortised per series); 4 threads, shared-vCPU cloud container, no GPU. Peak RSS includes ≈ 230 MB harness/data overhead. Repeated probe runs differed by ~10–25 % on the same model, so read these as order-of-magnitude. File: `inference_benchmark.csv`, `memory_benchmark.csv`.

| Model | median ms | p95 ms | amortised ms/series | peak RSS MB | weights MB | load s |
|---|---|---|---|---|---|---|
| last value / MA4 | 0.003 | 0.01 | 0.00 | 230 | 0 | 0 |
| ETS | 4.0 | 4.7 | 1.8 | 342 | – | – |
| ARIMA (c=8 / 52) | 53 / 92 | 115 / 267 | 51 / 103 | 340 | – | – |
| LightGBM | 0.5 | 0.7 | 0.03 | 313 | 0.5 | 0.6 |
| LSTM / N-BEATS | 0.2 | 0.3 | 0.01 | 940 / 925 | 0.03 / 0.9 | ~0 |
| Chronos-Bolt tiny / small / base | 5.8 / 17 / 38 | 6.7 / 24 / 49 | 0.4 / 1.1 / 2.9 | 1,235 / 1,387 / 1,994 | 35 / 191 / 821 | 2.0–2.6 |
| Chronos-2 | 24 | 35 | 2.7 | 1,665 | 478 | 1.9 |
| Chronos-3 small | 47 | 84 | 7.4 (19 at c=52) | 2,064 | 311 | 2.2 |
| Chronos-3 base | 148 | 259 | 26 (73 at c=52) | 3,882 | 947 | 2.6 |
| Chronos-T5 small (c=8 / 52) | 83 / 116 | 99 / 129 | 28 / 52 | 1,738 / 2,429 | 185 | 2.2 |
| TimesFM 2.5 | 75 / 107 | 104 / 117 | 89 / 92 | 2,687 | 925 | 1.2 |

Training (pooled models, 80,000 windows, 4 threads): LightGBM 33–58 s per context length, LSTM ≈ 34 s, N-BEATS ≈ 100 s. Foundation models: no training, ~2 s load from local disk (cold-network download times in `configs/model_download_log.json`).

Implication: the most accurate model at 52 weeks (Chronos-3 small) costs ~100× the latency and ~7× the memory of LightGBM for a 4 % WAPE gain that is not significant against LightGBM under global correction. The cheapest FM that is not clearly worse than the rest at long context is **Chronos-2** (24–33 ms, 1.7 GB).

## 7. Model selection under an explicit budget

Assumed budget (configurable; `configs/*.yaml → business`): p95 ≤ 100 ms at batch 1, amortised ≤ 36 ms/series, peak RSS ≤ 2,048 MB, 4 vCPU. Rule: among in-budget models choose the least complex one whose paired upper-95 % MAE excess over the best in-budget model is ≤ 10 % of the best's MAE; ties → lowest latency (`model_selection.csv`).

| | n=100 | n=500 |
|---|---|---|
| C (8 wk) | **LightGBM** (best in budget: N-BEATS) | **LightGBM** (best in budget: LSTM) |
| LH52 (52 wk) | ETS (best in budget: Chronos-2) | 4-wk moving average (best in budget: Chronos-2) |
| Out of budget | ARIMA (latency), Chronos-T5 (latency, memory), TimesFM 2.5 (latency, memory, amortised), Chronos-3 base (latency, memory), Chronos-3 small (memory, 2,064 vs 2,048 MB) | same probes |

Be careful with the LH52 row: a 10 % equivalence margin is generous. Chronos-3 small is significantly better than the moving average at 52 weeks (above) yet would be selected out for a 2 MB budget overrun; if accuracy is worth more to the business than 10 %-equivalence, loosen the margin or raise the memory budget and Chronos-2/Chronos-3-small become the pick for long histories.

## 8. Limitations (all of them matter)

1. **Not fashion; VISUELLE not used.** M5 launches are food/household/hobby item-store pairs; no images, no price, no promotions, no markdowns, no seasonality beyond weekly aggregation. The negative short-history result for FMs may or may not transfer.
2. "Launch" = first priced week, not a verified product introduction; a store may have started stocking an existing item.
3. n = 100 / 500 series from 92 / 350 items — correlated; the n=100 run is dominated by one series. 12-week lifecycles contain only 4 horizon points per series.
4. Pooled models have a structural advantage (in-domain training). This is the realistic setting but is not a pure zero-shot-vs-zero-shot comparison; no fine-tuned FM was evaluated (outside scope; not run).
5. Intermittent, heavy-tailed demand: WAPE is demand-weighted and can hide behaviour on slow movers; per-series MASE/RMSSE were not used because many contexts are all zero (denominator undefined).
6. FMs use median point forecasts, statistical models the mean; with skewed counts this matters for MAE/WAPE and is not equalised.
7. Latency/memory are shared-vCPU container measurements on one CPU; no GPU numbers; ±10–25 % run-to-run.
8. Possible FM pre-training overlap with M5 cannot be excluded (§4).
9. Newest releases not covered: TimesFM 3.0 (non-commercial licence), Chronos-3 tiny/mini/large, TimeGPT.
10. The `Dockerfile` has not been build-tested (the PyTorch CPU wheel index is not reachable from the authoring sandbox); CI installs and tests the package from scratch on Python 3.11/3.12/3.13.
11. Statistical tests: 528 comparisons; "significant" means bootstrap CI excludes 0 *and* Holm p < 0.05. I flag where within-experiment and global corrections disagree. P-values are not a substitute for the effect sizes.

## 9. Reproduce

```bash
make setup && make test && make benchmark && make evaluate     # primary run + probes + report
make extended                                                  # n=500 (≈ 1.5 h on 4 shared vCPU)
```
