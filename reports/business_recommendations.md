# Business recommendations

Evidence base: `research_report.md` (M5 retail launches, **not fashion**; 500 evaluation series, 350 items; CPU benchmark). Treat everything below as a hypothesis to be validated on your own launch data before it drives buying decisions.

## Decision framework

| Situation at forecast time | Recommendation | Why (n=500 unless stated) |
|---|---|---|
| **No sales yet** (pre-launch) | Do **not** expect any of these models to help. Use attribute-/image-/price-based or analogue-product methods (outside this study). Category lifecycle curve is the floor, not a solution. | Z0 WAPE 1.07 — worse than forecasting zero. FMs cannot run with zero observations. |
| **2 weeks** of sales | Last value, or pooled LightGBM if you have launch history. Do not pay for an FM. | All models 0.61–0.65 WAPE; differences are inside noise. Last value 0.621, LightGBM 0.609, best FM 0.620. |
| **4 weeks** | Pooled LightGBM or LSTM trained on your past launches. | LSTM 0.507, LightGBM 0.522, best FM 0.525, last value 0.533. Pooled models significantly beat the dev-selected baseline (global Holm p < 0.001). |
| **8 weeks** | **Pooled LightGBM** (selected by the budget rule; LSTM/N-BEATS equivalent). Moving average (4) if you have no launch history to train on. | LSTM 0.436, LightGBM 0.438; best FM 0.472 (= MA4 0.473). LightGBM significantly beats Chronos-3 base and Chronos-T5 (global p ≈ 0.03) and is two to three orders of magnitude cheaper per call (0.7 ms vs 35–260 ms p95). |
| **26–52 weeks** | **Pilot Chronos-2 (or Chronos-3 small if you can afford ~2.1 GB RAM / ~50 ms)** against your incumbent. Keep LightGBM as the challenger. | Chronos-3 small 0.398, Chronos-3 base 0.401, TimesFM 0.405, Chronos-2 0.410 vs LightGBM 0.415, MA4 0.429. FM vs MA4 gap is significant even globally (Chronos-3); FM vs LightGBM is **not** (global p = 0.42). |

## One recommended model

If a single answer is required: **pooled LightGBM, trained per context length on your own past launches, with the 4-week moving average as the fallback for launches without history.** It is within noise of the best model at every context length ≤ 13 weeks, near-best at 52 (0.415 vs 0.398), 0.5 ms median / 0.7 ms p95, 313 MB, trains in under a minute and needs no GPU or weight downloads.

**Where this recommendation is weakest:** it relies on having several thousand past launches to train on (5,000 here). A retailer without that history is in a different situation, where zero-shot FMs' only edge — needing no training data — would matter; this study cannot say how large that edge is at short context, because it does not appear in these results.

## Latency/cost budget used

p95 ≤ 100 ms (batch 1), amortised ≤ 36 ms per series (≈ 100k series within an hour on one 4-vCPU node), peak RSS ≤ 2 GB. These are my assumptions for a nightly/weekly replenishment batch, not given constraints; change them in `configs/*.yaml → business`. Numbers on shared vCPU, ±10–25 %.

| Model | in budget? | Note |
|---|---|---|
| LightGBM, LSTM, N-BEATS, ETS, MA4 | yes | ≤ 5 ms |
| Chronos-Bolt tiny/small/base, Chronos-2 | yes | 6–50 ms, 1.2–2.0 GB |
| ARIMA | no | 53–92 ms median, 115–267 ms p95 |
| Chronos-3 small | no (memory 2,064 MB vs 2,048) | borderline; 47 ms median, 84 ms p95 |
| Chronos-3 base | no | 148 / 259 ms, 3.9 GB |
| TimesFM 2.5 | no | 75–107 ms, 2.7 GB; amortised 89 ms/series gives no batching benefit on CPU |
| Chronos-T5 small | no | 83–116 ms, up to 2.4 GB; badly under-covers intervals |

A GPU would change the latency picture for Chronos-3/TimesFM; it was not measured, so it is not claimed.

## Is an FM commercially justified?

* **Short history (≤ 8 weeks): no.** More cost, no accuracy gain, and weaker interval calibration for some checkpoints. This is the central finding and it is robust at n=500 (not at n=100, where one product dominates).
* **Long history (≥ 26 weeks): maybe.** 4–8 % WAPE improvement over LightGBM/MA4 at ~50–100× the latency. Whether that pays depends on the value of a point of WAPE for those SKUs; no business-value model was built here. Recommended path: shadow-run Chronos-2 on your top-volume long-history SKUs for one season and compare against the incumbent on your data.
* **Licences:** Chronos (Bolt, T5, 2, 3) and TimesFM 2.5 are Apache-2.0. TimesFM 3.0 is under a non-commercial licence (not run) — check before considering it. TimeGPT requires a paid API (not run).
* **Operational cost not measured:** model serving, versioning of pinned weights (≈ 0.3–0.9 GB each), monitoring. Pooled models need retraining; FMs do not, which is a real maintenance advantage.

## What to do before trusting any of this

1. Re-run `ffm run --config …` on your own launch table (same `launch_meta.parquet` / `launch_matrix.npy` schema; see `data/README.md`). VISUELLE 2.0 can be plugged in the same way if you obtain it from the authors.
2. Replace the assumed latency/memory budget with your real one.
3. Check pre-training overlap for your own series if they are public.
4. Evaluate by SKU value or margin, not just unit WAPE; the evaluation is demand-weighted so heavy sellers dominate.
5. Add price/promotion covariates and images — none of the models here use them, and for fashion they are usually the point.
