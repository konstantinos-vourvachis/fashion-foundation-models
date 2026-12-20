"""``ffm evaluate``: compute every required report artefact from cached, executed results."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..benchmark.runner import load_dataset, prepare_group
from . import analysis as A
from . import figures as F


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def evaluate_all(cfg: dict, log=print):
    out = Path(cfg["reports_dir"]); fig = out / "figures"; fig.mkdir(parents=True, exist_ok=True)
    art = Path(cfg["artifacts_dir"])
    H, B, alpha = cfg["horizon"], cfg["stats"]["bootstrap"], cfg["stats"]["alpha"]
    units, df, targets = A.load_units(cfg)
    probe = None
    if (art / "probe_raw.json").exists():
        probe = pd.read_json(art / "probe_raw.json")
    log(f"{len(units)} units, {len(df)} prediction rows")

    # ---- leaderboard & paired statistics ---------------------------------------------------
    lb, boots = A.leaderboard(df, units, H, B, cfg["seed"])
    lb.to_csv(out / "model_leaderboard.csv", index=False)
    comps = A.paired_comparisons(cfg, df, H, boots, alpha)
    comps.to_csv(out / "statistical_comparisons.csv", index=False)
    seg = A.segments(df, H); seg.to_csv(out / "performance_by_segment.csv", index=False)
    fail = A.failure_table(cfg, units, df, H); fail.to_csv(out / "model_failures.csv", index=False)

    # ---- context-length and fixed-origin tables --------------------------------------------
    proto = {"launch_aligned": "launch-aligned (history = all weeks since launch)",
             "fixed_origin": "fixed origin (identical target weeks for every context)"}
    cl = lb[lb.exp_kind.isin(["launch_aligned", "fixed_origin"]) | lb.experiment.eq("C")].copy()
    cl["protocol"] = np.where(cl.group == "long56", "fixed origin: target weeks 53-56",
                      np.where(cl.exp_kind == "launch_aligned", "launch-aligned: forecast starts right after the history",
                               "fixed origin: target weeks 9-12"))
    cl.loc[cl.experiment == "C", "protocol"] = "launch-aligned = fixed origin (history weeks 1-8, target weeks 9-12)"
    cols = ["group", "protocol", "experiment", "context", "origin", "model", "family", "n", "mae", "mae_ci_lo", "mae_ci_hi",
            "wape", "wape_ci_lo", "wape_ci_hi", "rmse", "bias_pct"]
    cl[cols].sort_values(["group", "protocol", "model", "context"]).to_csv(out / "context_length_experiments.csv", index=False)
    fo = lb[(lb.exp_kind == "fixed_origin") | (lb.experiment == "C")].copy()
    fo["experiment_label"] = fo.experiment.replace({"C": "F8 (= C)"})
    fo.drop(columns=["family"]).assign(family=fo.family.astype(str)).to_csv(out / "fixed_origin_results.csv", index=False)

    # ---- predictions -----------------------------------------------------------------------
    pcols = ["group", "experiment", "model", "series_id", "item_id", "cat_id", "status"] + \
            [f"y{h}" for h in range(1, H + 1)] + [f"f{h}" for h in range(1, H + 1)] + \
            [f"q10_{h}" for h in range(1, H + 1)] + [f"q90_{h}" for h in range(1, H + 1)]
    df[[c for c in pcols if c in df]].to_csv(out / "predictions.csv", index=False)

    # ---- inference / memory benchmark ------------------------------------------------------
    sel_tables = []
    if probe is not None and len(probe):
        pr = probe.copy()
        pr["family"] = pr.model.map(A.family_of)
        train = units[units.group.isin(pr.group.unique())].groupby(["group", "model", "context"]).fit_s.first().reset_index().rename(columns={"fit_s": "train_s"})
        inf = pr.merge(train, on=["group", "model", "context"], how="left")
        inf["throughput_series_per_s_batch"] = 1000.0 / inf.batch_ms_per_series
        inf["hardware_note"] = "see run_manifest.json; threads column = torch/lightgbm threads; statistical/baseline models single-threaded"
        icols = ["group", "model", "family", "context", "status", "reason", "threads", "batch_size_single", "batch_size_amortised", "n_calls",
                 "import_s", "load_s", "first_call_ms", "median_ms", "p95_ms", "batch_ms_per_series", "throughput_series_per_s_batch", "train_s", "hardware_note"]
        inf[[c for c in icols if c in inf]].to_csv(out / "inference_benchmark.csv", index=False)
        mem = inf.copy()
        mem["peak_over_import_mb"] = mem.peak_rss_mb - mem.rss_after_import_mb
        mem["load_delta_mb"] = mem.rss_after_load_mb - mem.rss_after_import_mb
        mem["storage_mb"] = mem.storage_bytes / 1e6
        mcols = ["group", "model", "family", "context", "status", "rss_start_mb", "rss_after_import_mb", "rss_after_load_mb", "peak_rss_mb",
                 "peak_over_import_mb", "load_delta_mb", "storage_mb", "n_params"]
        mem[[c for c in mcols if c in mem]].to_csv(out / "memory_benchmark.csv", index=False)
        bz = cfg.get("business", {})
        for g, exp in (("lifecycle12", "C"), ("long56", "LH52")):
            if g in cfg["groups"] and exp in set(lb.experiment):
                sel_tables.append(A.select_model(lb, df, boots, pr, g, exp, H, bz.get("p95_latency_ms", 100),
                                                 bz.get("peak_memory_mb", 2048), bz.get("amortised_ms_per_series", 36), alpha, bz.get("equivalence_margin", 0.10)))
        if sel_tables:
            pd.concat(sel_tables).to_csv(out / "model_selection.csv", index=False)
    else:
        for n in ("inference_benchmark.csv", "memory_benchmark.csv"):
            pd.DataFrame({"note": ["probes not run for this configuration (run `ffm probe`)"]}).to_csv(out / n, index=False)

    # ---- figures ---------------------------------------------------------------------------
    if "lifecycle12" in cfg["groups"]:
        F.leaderboard_bars(lb, fig, "lifecycle12", "C")
        F.leaderboard_bars(lb, fig, "lifecycle12", "A")
        F.context_length(lb, fig, "lifecycle12", ["launch_aligned"], "02a_accuracy_by_context_launch_aligned.png",
                         "Accuracy vs history length - launch-aligned (A: 2w, B: 4w, C: 8w)",
                         note="Different targets per point (A: weeks 3-6, B: weeks 5-8, C: weeks 9-12): not comparable across contexts - see the fixed-origin charts.")
        F.context_length(lb, fig, "lifecycle12", ["fixed_origin"], "02b_accuracy_by_context_fixed_origin_w9_12.png",
                         "Accuracy vs history length - identical targets (weeks 9-12)")
    if "long56" in cfg["groups"]:
        F.leaderboard_bars(lb, fig, "long56", "LH52")
        F.context_length(lb, fig, "long56", ["fixed_origin"], "02c_accuracy_by_context_long_history.png",
                         "Accuracy vs history length 2-52 weeks - identical targets (weeks 53-56)",
                         note="Seasonal naive (valid only at 52 weeks, WAPE 0.67) is omitted; grey = other models. Marginal 95% CIs are ~+/-0.1 WAPE (n=100): most gaps are within noise.")
    fms = [m for m in lb.model.unique() if A.family_of(m) == "foundation"]
    g0, e0 = ("lifecycle12", "C")
    if probe is not None and len(probe):
        F.tradeoff(lb, pr, fig, g0, e0, "median_ms", "Median inference latency per series (ms, batch size 1, log scale)", "03_accuracy_vs_latency.png")
        F.tradeoff(lb, pr, fig, g0, e0, "peak_rss_mb", "Peak process memory (MB RSS, log scale)", "04_accuracy_vs_memory.png")
        F.interactive(lb, pr, fig, g0, e0)
    sub = lb[(lb.group == g0) & (lb.experiment == e0)].sort_values("wape")
    best_fm = sub[sub.family.astype(str) == "foundation"].model.iloc[0] if len(fms) else None
    best_non = sub[sub.family.astype(str) != "foundation"].model.iloc[0]
    ref = A.dev_selected(cfg, g0, e0) or "last_value"
    show = [best_fm, best_non, ref, "last_value"] if best_fm else [best_non, ref]
    show = list(dict.fromkeys(show))
    F.actual_vs_pred(df, lb, fig, g0, e0, show[:4], H)
    F.horizon_chart(lb, fig, g0, e0, H, list(dict.fromkeys(show + fms[:3])))
    F.category_chart(seg, lb, fig, g0, e0, list(dict.fromkeys(show)))
    F.variability_chart(seg, fig, g0, e0, list(dict.fromkeys(show)))
    F.failure_summary(fail, fig)
    F.ci_forest(comps, fig, g0, e0)
    if fms:
        F.error_distribution(df, fig, g0, e0, fms[:4] if len(fms) > 4 else fms, ref, H)
        # contexts for worked examples
        meta, Y, _ = load_dataset(cfg)
        P = prepare_group(cfg, g0, meta, Y)
        w = P["windows"][e0]
        F.set_contexts({(g0, e0, sid): c for sid, c in zip(w.series_ids, w.contexts)})
        ml = "lightgbm_lags" if "lightgbm_lags" in set(sub.model) else best_non
        F.worked_examples(df, fig, g0, e0, best_fm, ref, ml, H)

    # ---- metrics.json ----------------------------------------------------------------------
    def _clean(v):
        return None if (isinstance(v, float) and np.isnan(v)) else v
    mj = {"dataset_version": json.loads((art / "run_summary.json").read_text())["data_version"] if (art / "run_summary.json").exists() else None,
          "horizon_weeks": H, "n_eval_products": cfg["data"]["n_eval"], "metrics_definition": {
              "wape": "sum|f-y| / sum y", "mae": "mean|f-y| (units/week)", "bias_pct": "sum(f-y)/sum(y), + = over-forecast",
              "ci": "95% percentile bootstrap, resampling item clusters", "common_set": "series with valid forecasts from all models"},
          "leaderboard": {}}
    for r in lb.itertuples():
        d = mj["leaderboard"].setdefault(r.group, {}).setdefault(r.experiment, {"context": r.context, "origin": r.origin, "models": {}})
        d["models"][r.model] = {k: _clean(getattr(r, k)) for k in ("family", "n", "mae", "rmse", "wape", "wape_ci_lo", "wape_ci_hi", "bias", "bias_pct",
                                                                   "median_ae", "coverage_80", "width_80", "quantile_loss", "rank_wape")}
        d["models"][r.model]["family"] = str(r.family)
    (out / "metrics.json").write_text(json.dumps(mj, indent=1, default=float))

    # ---- run manifest ----------------------------------------------------------------------
    rs = json.loads((art / "run_summary.json").read_text()) if (art / "run_summary.json").exists() else {}
    dl = Path("configs/model_download_log.json")
    man = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit_at_evaluation": _git_sha(),
           "config": cfg, "data_version": rs.get("data_version"), "hardware": rs.get("hardware"),
           "cohorts": {g: v.get("cohorts") for g, v in rs.get("groups", {}).items()},
           "unit_status_counts": units.status.value_counts().to_dict(),
           "models_executed": sorted(units[units.status == "ok"].model.unique()),
           "models_with_no_ok_units": sorted(set(units.model) - set(units[units.status == "ok"].model)),
           "foundation_checkpoints": [{"name": s["name"], "repo": s["repo"], "revision": s["revision"]} for s in cfg["models"] if s["kind"] in ("chronos", "timesfm")],
           "model_download_log": json.loads(dl.read_text()) if dl.exists() else None,
           "reproduce": ["make setup", "make benchmark", "make evaluate"]}
    (out / "run_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log(f"wrote reports to {out}")
    return lb, comps
