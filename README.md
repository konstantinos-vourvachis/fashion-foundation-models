# Benchmarking Time-Series Foundation Models for Fashion and Retail Demand Forecasting

A reproducible benchmark of pretrained time-series foundation models (Chronos, TimesFM) against baselines, statistical, ML and deep-learning models for **new-product demand forecasting with 2, 4 and 8 weeks of history** (plus 13 / 26 / 52 weeks and a true zero-history case).

> **Honest scope statement.** The fashion dataset this was designed for (VISUELLE 2.0) is gated behind a request form and could not be obtained legally and non-interactively. **All results are on M5 (Walmart food/household/hobby item-store launches), not fashion.** A synthetic fashion-style generator exists only for tests and the demo and is never reported as a result. See [data/README.md](data/README.md).

## Findings (n = 500 evaluation series, 8 foundation models, CPU)

| Question | Answer |
|---|---|
| Do foundation models beat other approaches with 2–8 weeks of history? | **No.** Best FM vs best non-FM WAPE: 2 wk 0.620 vs 0.609, 4 wk 0.525 vs 0.507, 8 wk 0.472 vs **0.436** (pooled LSTM/LightGBM). No FM is significantly better than a 4-week moving average at short context. |
| With 52 weeks of history? | FMs are nominally best (Chronos-3 small 0.398, Chronos-3 base 0.401, TimesFM 2.5 0.405, Chronos-2 0.410) vs LightGBM 0.415, 4-wk MA 0.429. Gain over naive baselines is significant; gain over **LightGBM is not** under global multiple-comparison correction (p = 0.42). |
| Zero history (no sales yet)? | Nothing here works: category-lifecycle curve WAPE 1.07 — worse than predicting zero. FMs need ≥ 1 observation. "Zero-shot" ≠ "zero-history". |
| Cost? | LightGBM 0.5 ms / 313 MB. Chronos-2 24 ms / 1.7 GB. Chronos-3 small 47 ms / 2.1 GB. Chronos-3 base 148 ms / 3.9 GB. TimesFM 2.5 75–107 ms / 2.7 GB. (shared 4-vCPU cloud container; ±10–25 %) |
| Recommended | Pooled LightGBM trained on your own past launches; 4-week moving average as fallback. Pilot Chronos-2 for SKUs with ≥ 26 weeks of history. |

**Caveats that change how to read this:** (1) M5 is not fashion; (2) the n = 100 run is dominated by one product (34–40 % of demand), so its ranking is unreliable — conclusions rest on n = 500; (3) pooled models are trained on 5,000 earlier launches, an advantage zero-shot FMs lack; (4) FM pre-training overlap with M5 cannot be ruled out (Chronos-3's published data list does not mention M5; other cards could not be verified). Full discussion: [reports/research_report.md](reports/research_report.md), decisions: [reports/business_recommendations.md](reports/business_recommendations.md).

### Leaderboard, 8-week history (experiment C, WAPE, n = 500, 95 % item-cluster bootstrap)

| Model | WAPE | 95 % CI |
|---|---|---|
| LSTM (pooled) | **0.436** | 0.354–0.538 |
| LightGBM (pooled) | 0.438 | 0.357–0.538 |
| N-BEATS (pooled) | 0.444 | 0.359–0.552 |
| Chronos-Bolt small | 0.472 | 0.408–0.560 |
| TimesFM 2.5 | 0.473 | 0.412–0.558 |
| Moving average (4) | 0.473 | 0.387–0.581 |
| Chronos-2 | 0.476 | 0.415–0.560 |
| ETS / ARIMA | 0.478 / 0.478 | 0.39–0.59 |
| Chronos-3 small / base | 0.488 / 0.508 | 0.40–0.60 / 0.45–0.59 |
| Last value | 0.501 | 0.409–0.610 |
| Chronos-T5 small | 0.515 | 0.467–0.585 |
| Croston-SBA | 0.619 | 0.561–0.705 |

The CIs overlap almost everywhere: this is a ranking of point estimates, and paired tests (in `reports/*/statistical_comparisons.csv`) are what carry the claims.

![context length](reports/extended/figures/02c_accuracy_by_context_long_history.png)

## What was run

| Family | Models |
|---|---|
| Baselines | last value, historical mean, moving average (4), seasonal naive (valid only at ≥ 52 weeks), category lifecycle curve (the only zero-history model) |
| Statistical | ETS, ARIMA, Croston-SBA (statsforecast; minimum history measured, not assumed: ETS 7, ARIMA 8, Croston 2) |
| ML | LightGBM direct multi-horizon on lags |
| Deep | pooled LSTM, N-BEATS (trained once per context length on earlier launches) |
| **Foundation (real checkpoints, zero-shot, pinned revisions)** | Chronos-Bolt tiny/small/base, Chronos-T5-small, Chronos-2, Chronos-3 small/base, TimesFM 2.5-200M |
| **Not run** | TimeGPT (paid API, no key); TimesFM 2.0-500M (installed `timesfm` exposes only the 2.5 architecture; not substituted); TimesFM 3.0 (non-commercial licence); Chronos-3 tiny/mini/large |

No foundation model is simulated or replaced by a conventional model under its name; failures/non-applicability are recorded in `reports/model_failures.csv` (0 failed units for every executed model). Every unit of work is cached and tracked in MLflow (`artifacts/mlflow.db`, params include checkpoint revision, dataset version, seed, hardware).

## Architecture

```mermaid
flowchart LR
  Z[Zenodo M5 zip<br/>SHA-256 verified] --> D[ffm.data.m5<br/>launch table + cohorts]
  D -->|dev launches| T[pooled training windows]
  D -->|eval launches| W[leak-free eval windows<br/>context only, targets hidden]
  T --> P[LightGBM · LSTM · N-BEATS<br/>category lifecycle]
  W --> M[baselines · ETS/ARIMA/Croston<br/>Chronos · TimesFM frozen]
  P --> R[ffm.benchmark.runner<br/>resumable per-unit cache]
  M --> R
  R --> ML[(MLflow)]
  R --> X[probe: fresh process per model<br/>latency · memory · load]
  R --> E[ffm.evaluation<br/>metrics · cluster bootstrap · Holm<br/>model selection under budget]
  X --> E
  E --> O[reports/ CSV · JSON · figures · markdown]
  I[ffm-forecast CLI] --> M
```

Code layout: `src/ffm/{data,models,benchmark,evaluation,inference}`, `configs/`, `tests/`, `notebooks/`, `reports/`.

## Methodology in brief

* **Windows.** Context = last *c* observed weeks since launch; horizon = next 4 weeks. Launch-aligned experiments A/B/C (c = 2/4/8, origin = c). Fixed-origin experiments F2/F4 (same weeks 9–12 targets, contexts of 2/4 vs 8 weeks → identical products and targets across contexts). `long56`: origin 52, contexts 2…52, targets weeks 53–56.
* **No leakage.** Chronological split (dev launches end ≤ week 130 < evaluation launches); pooled models see dev data only; FM weights frozen; eligibility uses no sales values; no padding — a model with insufficient history is "not applicable", not silently filled. Tests assert that corrupting the hidden future leaves predictions bit-identical (synthetic data, every conventional model; and real FMs in `make test-slow`), and that predictions don't depend on other series in the batch.
* **Metrics.** MAE, RMSE, WAPE, signed bias, median AE, per-horizon accuracy, 80 % interval coverage and width, quantile loss; training time, load time, median / p95 latency, peak RSS, storage.
* **Statistics.** Item-cluster bootstrap (B = 5000, seed 42) with shared indices so comparisons are paired; Wilcoxon + Holm per experiment, plus a global Holm over all comparisons; "significant" requires **both** CI excluding 0 and p < 0.05. Reported as ΔMAE and relative WAPE improvement. Sensitivity column excluding the single largest product.
* **Selection under a budget.** p95 ≤ 100 ms, ≤ 36 ms/series amortised, ≤ 2 GB RSS (assumptions, configurable). Among in-budget models pick the least complex one demonstrably within 10 % of the best.

## Quickstart

```bash
make setup                 # venv + CPU torch + all extras
make test                  # 39 fast tests, no network, no weights
make demo                  # synthetic end-to-end demo (labelled SYNTHETIC)
make benchmark             # download M5, run all experiments (resumable), probe latency/memory
make evaluate              # metrics, statistics, 12+ figures, reports/
make extended              # n=500 run (≈ 1.5 h on 4 shared vCPU)
make test-slow             # real pretrained checkpoints from local cache
make reproduce             # setup + test + benchmark + evaluate
```

If the Hugging Face "xet" host is blocked on your network: `export HF_HUB_DISABLE_XET=1` (the Makefile does).

Forecast a single series:

```bash
ffm-forecast --model ets --horizon 4 --series 3,5,9,14,12,10,9,8
ffm-forecast --model chronos_bolt_small --horizon 4 --series 3,5,9,14,12,10,9,8   # downloads the pinned checkpoint
```

Models refuse history shorter than their documented minimum instead of padding (`ffm-forecast --model arima --series 1,2` exits with an error).

## Outputs (`reports/`)

`metrics.json`, `model_leaderboard.csv`, `context_length_experiments.csv`, `fixed_origin_results.csv`, `inference_benchmark.csv`, `memory_benchmark.csv`, `statistical_comparisons.csv`, `predictions.csv`, `model_failures.csv`, `model_selection.csv`, `performance_by_segment.csv`, `run_manifest.json`, `research_report.md`, `business_recommendations.md`, `figures/` (leaderboards, accuracy vs context length ×3, accuracy vs latency/memory, actual vs predicted, per-horizon error, category and variability breakdown, failure summary, CI forest, error distributions, three worked examples, interactive HTML). `reports/extended/` is the n = 500 version (its `predictions.csv` is gzipped). Latency/memory probes were run once (`artifacts/primary/probe_raw.json`) and reused for the n = 500 model selection.

## Hardware used for the published numbers

Intel Xeon @ 2.30 GHz, 4 logical cores (shared-vCPU cloud container), 15.7 GB RAM, no GPU, Python 3.13, torch 2.16, 4 threads, batch 32 for accuracy runs, batch 1 for latency probes. Timings are indicative only.

## Reproducibility and licences

Seeds, checkpoint revisions, dataset hash and package versions are in `reports/run_manifest.json`; `requirements.lock` is a `pip freeze` of the authoring environment (it resolved CUDA-flavoured torch dependencies; CI and `make setup` install CPU torch). Code: MIT. M5: CC-BY-4.0 (Makridakis et al.). Chronos (Apache-2.0), TimesFM 2.5 (Apache-2.0). No data, weights or credentials are committed.

## Three questions I would expect in a technical interview

**1. Your foundation models lose to LightGBM at 8 weeks. Isn't that an unfair comparison?**
It's a *different* comparison, and I say so. LightGBM was trained on 5,000 earlier launches from the same stores; the FMs saw only the 8 numbers. That's the realistic situation for a retailer with past launches, and an FM's selling point — no training data needed — is exactly what this setup doesn't reward. I'd report the result as "if you have launch history, use it", not "FMs are bad". What the benchmark does show without that caveat is that zero-shot FMs did not beat a 4-week moving average at short context.

**2. How do you know the n = 100 leaderboard isn't just noise?**
I don't — and the data say it mostly is. One item-store series carries 34–40 % of target demand; dropping it reorders the FMs against the moving average. That's why the n = 500 run exists (top product 8–11 %), why bootstrap resampling is by item rather than by series (series within an item are correlated), and why I report a second, stricter multiple-comparison correction. Several effects survive the within-experiment correction but not the global one (e.g. Chronos-3 small vs LightGBM at 52 weeks: p = 0.013 vs 0.42), and I report those as "not demonstrated".

**3. Why does a zero-shot model still need context? What happens at zero history?**
Zero-shot means the *weights* are not adapted to your data; the model still conditions on observed values at inference. It infers level, trend, scale and noise from the context window. With 2 observations there is almost nothing to infer, so it falls back on a generic pretraining prior — which is why FMs hardly differ from last-value at 2 weeks (WAPE 0.62 vs 0.62). With 0 observations there is no input at all: every FM here is "not applicable", and the only model that can forecast is a category curve built from other products — which scores 1.07 WAPE, worse than predicting zero. A true cold-start needs external information (attributes, images, price, analogue products), which these models do not use.

## Limitations

See §8 of [reports/research_report.md](reports/research_report.md): not fashion data; "launch" proxy; correlated series; pooled-vs-zero-shot asymmetry; median-vs-mean point forecasts; shared-vCPU timings; possible pre-training overlap; newest releases (TimesFM 3.0, larger Chronos-3) not run; Dockerfile not build-tested.
