"""Turn cached unit results into leaderboards, paired statistics, segment tables and failure logs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.registry import FAMILY_ORDER
from . import metrics as M
from . import stats as S

FAMILY = {"last_value": "baseline", "historical_mean": "baseline", "moving_average_4": "baseline",
          "seasonal_naive": "baseline", "category_lifecycle": "baseline", "ets": "statistical", "arima": "statistical",
          "croston_sba": "statistical", "lightgbm_lags": "ml", "lstm_pooled": "deep", "nbeats": "deep"}
BASELINES = ("last_value", "historical_mean", "moving_average_4", "seasonal_naive", "category_lifecycle")


def family_of(m: str) -> str:
    return FAMILY.get(m, "foundation")


def load_units(cfg) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (unit_meta, predictions_joined_with_targets, targets_by_group)."""
    art = Path(cfg["artifacts_dir"])
    metas, frames = [], []
    for p in sorted((art / "cache").glob("*.json")):
        j = json.loads(p.read_text())
        metas.append({k: j.get(k) for k in ("model", "kind", "group", "experiment", "context", "origin", "exp_kind",
                                            "status", "reason", "revision", "key", "load_s", "fit_s", "predict_wall_s",
                                            "n_params", "storage_bytes", "n_failed", "n_series")})
        if j["status"] == "ok":
            d = pd.read_parquet(p.with_suffix(".parquet")); d["group"] = j["group"]; frames.append(d)
    units = pd.DataFrame(metas)
    targets = {g: pd.read_parquet(art / g / "targets.parquet") for g in cfg["groups"] if (art / g / "targets.parquet").exists()}
    preds = pd.concat(frames, ignore_index=True)
    tg = pd.concat([t.assign(group=g) for g, t in targets.items()], ignore_index=True)
    df = preds.merge(tg, on=["group", "experiment", "series_id"], how="left", validate="m:1")
    df["family"] = df.model.map(family_of)
    return units, df, targets


def _arr(d: pd.DataFrame, prefix: str, H: int):
    return d[[f"{prefix}{h}" if prefix in ("f", "y") else f"{prefix}_{h}" for h in range(1, H + 1)]].to_numpy(float)


def common_sets(df: pd.DataFrame) -> dict:
    """Series with a valid forecast from *every* model that produced results for (group, experiment)."""
    out = {}
    for (g, e), d in df.groupby(["group", "experiment"]):
        valid = d[~d.status.str.startswith("failed") & d[["f1"]].notna().all(axis=1)]
        sets = [set(x.series_id) for _, x in valid.groupby("model")]
        out[(g, e)] = sorted(set.intersection(*sets)) if sets else []
    return out


def leaderboard(df: pd.DataFrame, units: pd.DataFrame, H: int, B: int, seed: int) -> tuple[pd.DataFrame, dict]:
    commons = common_sets(df)
    rows, boots = [], {}
    for (g, e), d in df.groupby(["group", "experiment"], sort=False):
        ids = commons[(g, e)]
        d = d[d.series_id.isin(ids)].sort_values("series_id")
        if d.empty:
            continue
        first = d[d.model == d.model.iloc[0]]
        boot = S.bootstrap_indices(len(first), first.item_id.to_numpy(), B, seed)
        boots[(g, e)] = boot
        top_id = first.assign(_tot=_arr(first, "y", H).sum(axis=1)).sort_values("_tot").series_id.iloc[-1]
        top_share = float(_arr(first, "y", H).sum(axis=1).max() / _arr(first, "y", H).sum()) if _arr(first, "y", H).sum() > 0 else float("nan")
        for m, x in d.groupby("model"):
            y, f = _arr(x, "y", H), _arr(x, "f", H)
            keep = (x.series_id != top_id).to_numpy()
            wape_x1 = M.wape(y[keep], f[keep]); mae_x1 = M.mae(y[keep], f[keep])
            q = {t: _arr(x, "q10" if t == 0.1 else "q90", H) for t in (0.1, 0.9)} if "q10_1" in x and x.q10_1.notna().all() else None
            if q is not None:
                q[0.5] = f
            s = M.summarize(y, f, q)
            lo, hi = S.bootstrap_metric_ci(y, f, boot, "wape")
            mlo, mhi = S.bootstrap_metric_ci(y, f, boot, "mae")
            u = units[(units.group == g) & (units.experiment == e) & (units.model == m)].iloc[0]
            ex = x.iloc[0]
            rows.append({"group": g, "experiment": e, "model": m, "family": family_of(m), "n": s.pop("n"), "wape_ci_lo": lo,
                         "wape_ci_hi": hi, "mae_ci_lo": mlo, "mae_ci_hi": mhi, **s,
                         "wape_excl_top1": wape_x1, "mae_excl_top1": mae_x1, "top1_product": top_id, "top1_share_of_demand": top_share,
                         "n_failed_total": int(u.n_failed or 0), "fit_s": u.fit_s, "load_s": u.load_s})
    lb = pd.DataFrame(rows)
    lb["rank_wape"] = lb.groupby(["group", "experiment"]).wape.rank(method="min").astype(int)
    lb["rank_mae"] = lb.groupby(["group", "experiment"]).mae.rank(method="min").astype(int)
    lb["rank_wape_excl_top1"] = lb.groupby(["group", "experiment"]).wape_excl_top1.rank(method="min").astype(int)
    em = units[["group", "experiment", "context", "origin", "exp_kind"]].drop_duplicates()
    lb = lb.merge(em, on=["group", "experiment"], how="left")
    lb["family"] = pd.Categorical(lb.family, FAMILY_ORDER, ordered=True)
    return lb.sort_values(["group", "origin", "context", "rank_wape"]).reset_index(drop=True), boots


def dev_selected(cfg, group: str, experiment: str) -> str | None:
    p = Path(cfg["artifacts_dir"]) / group / "dev_baseline_selection.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[(d.experiment == experiment) & d.dev_wape.notna()]
    return d.sort_values("dev_wape").model.iloc[0] if len(d) else None


def paired_comparisons(cfg, df, H, boots, alpha=0.05) -> pd.DataFrame:
    commons = common_sets(df)
    rows = []
    for (g, e), d0 in df.groupby(["group", "experiment"], sort=False):
        ids = commons[(g, e)]
        if not ids or (g, e) not in boots:
            continue
        d = d0[d0.series_id.isin(ids)].sort_values(["model", "series_id"])
        by = {m: x for m, x in d.groupby("model")}
        boot = boots[(g, e)]
        y_all = _arr(d[d.model == d.model.iloc[0]], "y", H)
        first = d[d.model == d.model.iloc[0]]
        top_id = first.assign(_t=y_all.sum(axis=1)).sort_values("_t").series_id.iloc[-1]
        keep = (first.series_id != top_id).to_numpy()
        boot_x = S.bootstrap_indices(int(keep.sum()), first.item_id.to_numpy()[keep], len(boot), 12345)
        ref_names = {"last_value": "last_value", "dev_selected_baseline": dev_selected(cfg, g, e), "lightgbm_lags": "lightgbm_lags"}
        for ref_label, ref in ref_names.items():
            if ref is None or ref not in by:
                continue
            ry, rf = _arr(by[ref], "y", H), _arr(by[ref], "f", H)
            rerr = np.mean(np.abs(rf - ry), axis=1)
            block = []
            for m, x in by.items():
                if m == ref:
                    continue
                y, f = _arr(x, "y", H), _arr(x, "f", H)
                err = np.mean(np.abs(f - y), axis=1)
                md, lo, hi = S.paired_bootstrap_mean_diff(err, rerr, boot, alpha)
                mdx, lox, hix = S.paired_bootstrap_mean_diff(err[keep], rerr[keep], boot_x, alpha)
                rel, rlo, rhi = S.paired_bootstrap_rel_improvement(y, f, rf, boot, alpha)
                block.append({"group": g, "experiment": e, "model": m, "family": family_of(m), "reference": ref_label,
                              "reference_model": ref, "n_pairs": len(err), "mean_mae_diff": md, "diff_ci_lo": lo, "diff_ci_hi": hi,
                              "rel_wape_improvement": rel, "rel_ci_lo": rlo, "rel_ci_hi": rhi,
                              "mean_mae_diff_excl_top1": mdx, "diff_ci_lo_excl_top1": lox, "diff_ci_hi_excl_top1": hix,
                              "win_rate": float(np.mean(err < rerr)), "tie_rate": float(np.mean(err == rerr)),
                              "wilcoxon_p": S.wilcoxon_p(err, rerr), "bootstrap_B": len(boot),
                              "bootstrap_unit": "item cluster"})
            if block:
                adj = S.holm([b["wilcoxon_p"] for b in block])
                for b, p in zip(block, adj):
                    b["p_holm"] = float(p)
                    b["significant"] = S.significant(b["diff_ci_lo"], b["diff_ci_hi"], p, alpha)
                    b["verdict"] = ("significantly better" if b["significant"] and b["mean_mae_diff"] < 0 else
                                    "significantly worse" if b["significant"] else "no significant difference")
                rows += block
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm_global"] = S.holm(out.wilcoxon_p.to_numpy())          # one family: every comparison in this file
        out["significant_global"] = [S.significant(r.diff_ci_lo, r.diff_ci_hi, r.p_holm_global, alpha) for r in out.itertuples()]
        out["n_comparisons_global"] = len(out)
    return out


def segments(df: pd.DataFrame, H: int) -> pd.DataFrame:
    """Accuracy by category and by (observable) demand variability of the context."""
    commons = common_sets(df)
    rows = []
    for (g, e), d0 in df.groupby(["group", "experiment"], sort=False):
        d0 = d0[d0.series_id.isin(commons[(g, e)])].copy()
        ctx = d0.drop_duplicates("series_id")[["series_id", "context_cv", "context_all_zero", "context_zeros"]]
        valid = ctx.context_cv.dropna()
        if len(valid) >= 6:
            t1, t2 = valid.quantile([1 / 3, 2 / 3])
            lab = lambda v, z: ("all-zero context" if z else "undefined (<2 pts)" if np.isnan(v) else
                                "low CV" if v <= t1 else "mid CV" if v <= t2 else "high CV")
        else:
            lab = lambda v, z: "all-zero context" if z else "n/a"
        vmap = {r.series_id: lab(r.context_cv, r.context_all_zero) for r in ctx.itertuples()}
        d0["variability"] = d0.series_id.map(vmap)
        d0["intermittent_ctx"] = np.where(d0.context_zeros > 0, "context has zero weeks", "no zero weeks in context")
        for seg_type, col in (("category", "cat_id"), ("variability", "variability"), ("intermittency", "intermittent_ctx")):
            for (m, s), x in d0.groupby(["model", col]):
                y, f = _arr(x, "y", H), _arr(x, "f", H)
                rows.append({"group": g, "experiment": e, "segment_type": seg_type, "segment": s, "model": m,
                             "family": family_of(m), "n": len(x), "mae": M.mae(y, f), "wape": M.wape(y, f),
                             "bias_pct": M.bias_pct(y, f)})
    return pd.DataFrame(rows)


def failure_table(cfg, units: pd.DataFrame, df_all: pd.DataFrame, H: int, top_k: int = 5) -> pd.DataFrame:
    rows = []
    for u in units.itertuples():
        if u.status in ("not_applicable", "unavailable"):
            rows.append({"kind": u.status, "group": u.group, "experiment": u.experiment, "model": u.model, "series_id": "",
                         "detail": u.reason, "context_len": u.context})
    for r in df_all[df_all.status != "ok"].itertuples():
        kind = "exception_or_non_finite" if r.status.startswith("failed") else "documented_processing"
        rows.append({"kind": kind, "group": r.group, "experiment": r.experiment, "model": r.model, "series_id": r.series_id,
                     "detail": r.status, "context_len": ""})
    for m in cfg.get("unavailable_models", []) or []:
        rows.append({"kind": "model_not_executed", "group": "", "experiment": "", "model": m["name"], "series_id": "",
                     "detail": m["reason"], "context_len": ""})
    # all-zero contexts are *kept* in every experiment; log how many there are
    for (g, e), x in df_all.drop_duplicates(["group", "experiment", "series_id"]).groupby(["group", "experiment"]):
        n0 = int(x.context_all_zero.sum())
        if n0:
            rows.append({"kind": "all_zero_context_kept", "group": g, "experiment": e, "model": "(all)", "series_id": "",
                         "detail": f"{n0} of {len(x)} evaluation series have an all-zero context; kept in every metric", "context_len": ""})
    # worst cases: foundation model loses most against the dev-selected baseline
    for (g, e), d0 in df_all.groupby(["group", "experiment"], sort=False):
        ref = dev_selected(cfg, g, e)
        if ref is None or ref not in set(d0.model):
            continue
        rd = d0[d0.model == ref].set_index("series_id")
        rerr = (np.abs(_arr(rd, "f", H) - _arr(rd, "y", H))).mean(axis=1)
        rerr = pd.Series(rerr, index=rd.index)
        for m, x in d0[d0.family == "foundation"].groupby("model"):
            x = x.set_index("series_id")
            err = pd.Series(np.abs(_arr(x, "f", H) - _arr(x, "y", H)).mean(axis=1), index=x.index)
            worse = (err - rerr.reindex(err.index)).sort_values(ascending=False).head(top_k)
            for sid, dlt in worse.items():
                ctx_note = f"ctx_mean={x.loc[sid, 'context_mean']:.2f} ctx_zeros={int(x.loc[sid, 'context_zeros'])} " \
                           f"actual_mean={_arr(x.loc[[sid]], 'y', H).mean():.2f} fm_mean_fc={_arr(x.loc[[sid]], 'f', H).mean():.2f}"
                rows.append({"kind": "worst_case_vs_dev_baseline", "group": g, "experiment": e, "model": m, "series_id": sid,
                             "detail": f"MAE worse than {ref} by {dlt:.2f} units; {ctx_note}", "context_len": ""})
    return pd.DataFrame(rows)


def select_model(lb, df, boots, probe, group, experiment, H, p95_budget_ms, mem_budget_mb, amort_budget_ms,
                 alpha=0.05, margin=0.10) -> pd.DataFrame:
    """Budget-constrained model selection (the decision rule documented in business_recommendations.md).

    1. keep models whose *measured* p95 latency (batch 1), amortised latency and peak RSS are inside the budget;
    2. find the most accurate of them (WAPE);
    3. a candidate is "demonstrably equivalent" if the *upper* 95 % paired cluster-bootstrap bound of
       (candidate MAE - best MAE) is <= ``margin`` x best MAE. Equivalence must be shown, not assumed from a
       wide interval that merely contains 0, so under-powered samples cannot hand the win to the simplest model;
    4. among the equivalent set (always containing the best) choose the *least complex* model (baseline <
       statistical < ML < deep < foundation), then the lowest latency.
    """
    sub = lb[(lb.group == group) & (lb.experiment == experiment)]
    d = sub[["model", "family", "wape", "wape_ci_lo", "wape_ci_hi", "mae", "n"]].copy()
    if probe is not None and len(probe):
        pr = probe[(probe.group == group) & (probe.status == "ok")][["model", "median_ms", "p95_ms", "batch_ms_per_series", "peak_rss_mb", "storage_bytes", "load_s"]]
        d = d.merge(pr, on="model", how="left")
    else:
        for c in ("median_ms", "p95_ms", "batch_ms_per_series", "peak_rss_mb", "storage_bytes", "load_s"):
            d[c] = np.nan
    d["within_budget"] = (d.p95_ms <= p95_budget_ms) & (d.peak_rss_mb <= mem_budget_mb) & (d.batch_ms_per_series <= amort_budget_ms)
    d["budget_failure"] = [
        "; ".join(x for x, bad in (("p95 latency", r.p95_ms > p95_budget_ms), ("peak memory", r.peak_rss_mb > mem_budget_mb),
                                   ("amortised latency", r.batch_ms_per_series > amort_budget_ms)) if bad) if not r.within_budget else ""
        for r in d.itertuples()]
    d["ops_complexity"] = d.family.astype(str).map({"baseline": 1, "statistical": 2, "ml": 3, "deep": 4, "foundation": 5}).astype(int)
    d = d.sort_values("wape").reset_index(drop=True)
    d["most_accurate_in_budget"] = False; d["equivalence_margin"] = margin; d["demonstrably_equivalent_to_best"] = False; d["selected"] = False
    d["paired_mae_diff_vs_best"] = np.nan; d["paired_ci_lo"] = np.nan; d["paired_ci_hi"] = np.nan
    ok = d[d.within_budget]
    if len(ok):
        ids = common_sets(df)[(group, experiment)]
        x = df[(df.group == group) & (df.experiment == experiment) & df.series_id.isin(ids)].sort_values(["model", "series_id"])
        err = {m: np.abs(_arr(g, "f", H) - _arr(g, "y", H)).mean(axis=1) for m, g in x.groupby("model")}
        boot = boots[(group, experiment)]
        best = ok.iloc[0].model
        d.loc[d.model == best, "most_accurate_in_budget"] = True
        for i, r in d[d.within_budget].iterrows():
            if r.model == best:
                d.loc[i, ["paired_mae_diff_vs_best", "paired_ci_lo", "paired_ci_hi"]] = 0.0
                d.loc[i, "demonstrably_equivalent_to_best"] = True; continue
            md, lo, hi = S.paired_bootstrap_mean_diff(err[r.model], err[best], boot, alpha)
            d.loc[i, ["paired_mae_diff_vs_best", "paired_ci_lo", "paired_ci_hi"]] = [md, lo, hi]
            d.loc[i, "demonstrably_equivalent_to_best"] = bool(hi <= margin * float(np.mean(err[best])))
        pick = d[d.demonstrably_equivalent_to_best].sort_values(["ops_complexity", "p95_ms", "wape"]).iloc[0].model
        d.loc[d.model == pick, "selected"] = True
    d["group"], d["experiment"], d["context"] = group, experiment, int(sub.context.iloc[0])
    return d
