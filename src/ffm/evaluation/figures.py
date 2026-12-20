"""Portfolio-quality figures (matplotlib) + two interactive Plotly pages. Only real, executed results are plotted."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito colour-blind-safe palette, one hue per model family
FAM_COLOR = {"baseline": "#7F7F7F", "statistical": "#8C564B", "ml": "#009E73", "deep": "#0072B2", "foundation": "#D55E00"}
FAM_LABEL = {"baseline": "Baseline", "statistical": "Statistical", "ml": "Machine learning", "deep": "Deep learning (pooled)",
             "foundation": "Foundation (zero-shot)"}
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 170, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
LABEL = {"last_value": "Last value", "historical_mean": "Hist. mean", "moving_average_4": "Moving avg (4)",
         "seasonal_naive": "Seasonal naive", "category_lifecycle": "Category lifecycle", "ets": "ETS", "arima": "ARIMA",
         "croston_sba": "Croston SBA", "lightgbm_lags": "LightGBM", "lstm_pooled": "LSTM (pooled)", "nbeats": "N-BEATS",
         "chronos_bolt_tiny": "Chronos-Bolt tiny", "chronos_bolt_small": "Chronos-Bolt small", "chronos_bolt_base": "Chronos-Bolt base",
         "chronos_t5_small": "Chronos-T5 small", "chronos_2": "Chronos-2", "chronos_3_small": "Chronos-3 small", "chronos_3_base": "Chronos-3 base", "timesfm_2p5_200m": "TimesFM 2.5",
         "timesfm_2p0_500m": "TimesFM 2.0 (not run)", "timegpt": "TimeGPT (not run)"}


def lab(m):
    return LABEL.get(m, m)


def _fam(lb, m):
    return str(lb[lb.model == m].family.iloc[0])


def _save(fig, out: Path, name: str):
    fig.tight_layout(); fig.savefig(out / name, bbox_inches="tight"); plt.close(fig)


def _legend_families(ax, fams, loc="upper left", anchor=(1.01, 1.0)):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FAM_COLOR[f], label=FAM_LABEL[f]) for f in FAM_COLOR if f in fams], loc=loc,
              bbox_to_anchor=anchor, fontsize=8, title="model family", title_fontsize=8)


def leaderboard_bars(lb, out, group, exp, title_extra=""):
    d = lb[(lb.group == group) & (lb.experiment == exp)].sort_values("wape", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(d) + 1.4))
    cols = [FAM_COLOR[str(f)] for f in d.family]
    ax.barh([lab(m) for m in d.model], d.wape, color=cols)
    ax.errorbar(d.wape, range(len(d)), xerr=[d.wape - d.wape_ci_lo, d.wape_ci_hi - d.wape], fmt="none", ecolor="black", capsize=2, lw=1)
    for i, v in enumerate(d.wape):
        ax.text(0.006, i, f"{v:.3f}", va="center", ha="left", fontsize=8, color="white", fontweight="bold")
    ax.set_xlabel("WAPE (lower is better)  -  bars: 95% item-cluster bootstrap CI")
    n = int(d.n.iloc[0]); ctx = int(d.context.iloc[0]); org = int(d.origin.iloc[0])
    ax.set_title(f"Leaderboard - {exp}: {ctx} weeks of history, forecast weeks {org + 1}-{org + 4}  (n={n}){title_extra}")
    _legend_families(ax, set(map(str, d.family)))
    _save(fig, out, f"01_leaderboard_{group}_{exp}.png")


HIGHLIGHT = ["last_value", "moving_average_4", "ets", "arima", "lightgbm_lags", "nbeats", "chronos_bolt_small",
             "chronos_2", "chronos_3_base", "timesfm_2p5_200m", "chronos_t5_small"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]


def context_length(lb, out, group, protocol_kinds, fname, title, models=None, note=""):
    d = lb[(lb.group == group) & (lb.exp_kind.isin(protocol_kinds))]
    if group == "lifecycle12" and "fixed_origin" in protocol_kinds:      # C is identical to F8 (history 1-8, target 9-12)
        d = pd.concat([d, lb[(lb.group == group) & (lb.experiment == "C")]])
    ms = [m for m in (models or HIGHLIGHT) if m in set(d.model)]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for m in sorted(set(d.model) - set(ms)):                      # context: every other model, thin grey
        x = d[d.model == m].sort_values("context")
        if len(x) > 1 and x.wape.max() < 0.62:
            ax.plot(x.context, x.wape, color="#CCCCCC", lw=0.8, zorder=1)
    for i, m in enumerate(ms):
        x = d[d.model == m].sort_values("context")
        fam = str(x.family.iloc[0]); c = FAM_COLOR[fam]
        ax.plot(x.context, x.wape, marker=MARKERS[i % len(MARKERS)], ms=5, color=c, lw=1.9 if fam == "foundation" else 1.3,
                ls="-" if fam != "baseline" else "--", label=lab(m), alpha=0.95, zorder=3)
    ax.set_xscale("log", base=2); ticks = sorted(d.context.unique()); ax.set_xticks(ticks); ax.set_xticklabels([int(c) for c in ticks])
    ax.minorticks_off()
    ax.set_xlabel("weeks of observed history (context length)"); ax.set_ylabel("WAPE (lower is better)")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, title="model (colour = family)", title_fontsize=8)
    if note:
        ax.annotate(note, (0.0, -0.17), xycoords="axes fraction", fontsize=7.5, color="#555")
    _save(fig, out, fname)


def tradeoff(lb, probe, out, group, exp, xcol, xlabel, fname, log=True):
    d = lb[(lb.group == group) & (lb.experiment == exp)].merge(
        probe[(probe.group == group) & (probe.status == "ok")][["model", xcol]], on="model", how="inner")
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.2))
    offs = [(6, 5), (6, -11), (-8, 7), (6, 14)]
    for k, r in enumerate(d.sort_values(xcol).itertuples()):
        ax.scatter(getattr(r, xcol), r.wape, s=70, color=FAM_COLOR[str(r.family)], edgecolor="white", zorder=3)
        o = offs[k % len(offs)]
        ax.annotate(lab(r.model), (getattr(r, xcol), r.wape), xytext=o, textcoords="offset points", fontsize=7.5,
                    ha="left" if o[0] > 0 else "right")
    # Pareto frontier (lower-left)
    pf = d.sort_values(xcol); best, front = np.inf, []
    for r in pf.itertuples():
        if r.wape < best:
            best = r.wape; front.append((getattr(r, xcol), r.wape))
    if len(front) > 1:
        ax.step(*zip(*front), where="post", color="black", lw=0.8, ls="--", alpha=0.6, label="Pareto frontier")
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("WAPE (lower is better)")
    ax.set_title(f"Accuracy vs {xlabel.split('(')[0].strip().lower()} - {exp}, n={int(d.n.iloc[0])}")
    _legend_families(ax, set(map(str, d.family)))
    _save(fig, out, fname)


def actual_vs_pred(df, lb, out, group, exp, models, H):
    d = df[(df.group == group) & (df.experiment == exp)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        x = d[d.model == m]
        a = x[[f"y{h}" for h in range(1, H + 1)]].mean(axis=1) + 0.5
        f = x[[f"f{h}" for h in range(1, H + 1)]].mean(axis=1) + 0.5
        ax.scatter(a, f, s=14, alpha=0.7, color=FAM_COLOR[str(x.family.iloc[0])], edgecolor="none")
        lim = [0.4, max(a.max(), f.max()) * 1.2]
        ax.plot(lim, lim, "k--", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(lab(m), fontsize=9.5); ax.set_xlabel("actual mean weekly units (+0.5)")
    axes[0].set_ylabel("forecast mean weekly units (+0.5)")
    fig.suptitle(f"Actual vs predicted, {exp} - mean over the 4-week horizon, log axes", fontweight="bold", y=1.02)
    _save(fig, out, "05_actual_vs_predicted.png")


def horizon_chart(lb, out, group, exp, H, models):
    d = lb[(lb.group == group) & (lb.experiment == exp) & lb.model.isin(models)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for r in d.itertuples():
        y = [getattr(r, f"mae_h{h}") for h in range(1, H + 1)]
        ax.plot(range(1, H + 1), y, marker="o", color=FAM_COLOR[str(r.family)], lw=1.5, alpha=0.9)
        ax.annotate(lab(r.model), (H, y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=FAM_COLOR[str(r.family)], va="center")
    ax.set_xticks(range(1, H + 1)); ax.set_xlabel("forecast horizon (weeks ahead)"); ax.set_ylabel("MAE (units / week)")
    ax.set_title(f"Error by forecast horizon - {exp}"); ax.set_xlim(0.8, H + 1.6)
    _legend_families(ax, set(map(str, d.family)))
    _save(fig, out, "06_horizon_error.png")


def category_chart(seg, lb, out, group, exp, models):
    d = seg[(seg.group == group) & (seg.experiment == exp) & (seg.segment_type == "category") & seg.model.isin(models)]
    cats = sorted(d.segment.unique())
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [d[(d.model == m) & (d.segment == c)].wape.mean() for c in cats]
        ax.bar(np.arange(len(cats)) + i * w, v, w, color=FAM_COLOR[str(d[d.model == m].family.iloc[0])], alpha=0.55 + 0.45 * (i % 2), edgecolor="white", label=lab(m))
    ax.set_xticks(np.arange(len(cats)) + 0.4 - w / 2)
    ax.set_xticklabels([f"{c}\n(n={int(d[(d.segment == c)].n.iloc[0])})" for c in cats])
    ax.set_ylabel("WAPE (lower is better)"); ax.set_title(f"Product category comparison - {exp}")
    ax.legend(ncol=2, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, out, "07_category_comparison.png")


def variability_chart(seg, out, group, exp, models):
    d = seg[(seg.group == group) & (seg.experiment == exp) & (seg.segment_type == "variability") & seg.model.isin(models)]
    order = [s for s in ("low CV", "mid CV", "high CV", "all-zero context") if s in set(d.segment)]
    if not order:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [d[(d.model == m) & (d.segment == c)].wape.mean() for c in order]
        ax.bar(np.arange(len(order)) + i * w, v, w, color=FAM_COLOR[str(d[d.model == m].family.iloc[0])], alpha=0.55 + 0.45 * (i % 2), edgecolor="white", label=lab(m))
    ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2)
    ax.set_xticklabels([f"{c}\n(n={int(d[d.segment == c].n.iloc[0])})" for c in order])
    ax.set_ylabel("WAPE"); ax.set_title(f"Accuracy by demand variability of the context (CV terciles) - {exp}")
    ax.legend(ncol=2, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, out, "12_variability_comparison.png")


def failure_summary(fail, out):
    d = fail[fail.kind != "worst_case_vs_dev_baseline"]
    if d.empty:
        return
    piv = d.groupby(["model", "kind"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(piv) + 1.8))
    cols = {"not_applicable": "#BBBBBB", "unavailable": "#CC79A7", "exception_or_non_finite": "#D55E00",
            "documented_processing": "#E69F00", "all_zero_context_kept": "#56B4E9", "model_not_executed": "#CC79A7"}
    left = np.zeros(len(piv))
    for k in piv.columns:
        ax.barh([lab(m) for m in piv.index], piv[k], left=left, color=cols.get(k, "#999"), label=k.replace("_", " "))
        left += piv[k].to_numpy()
    ax.set_xlabel("number of logged events (series x experiment, or experiment-level for not applicable)")
    ax.set_title("Model failure / applicability summary"); ax.legend(fontsize=8, loc="lower right")
    _save(fig, out, "08_model_failure_summary.png")


def ci_forest(comps, out, group, exp, reference="dev_selected_baseline"):
    d = comps[(comps.group == group) & (comps.experiment == exp) & (comps.reference == reference)].sort_values("rel_wape_improvement")
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.errorbar(d.rel_wape_improvement * 100, y, xerr=[(d.rel_wape_improvement - d.rel_ci_lo) * 100, (d.rel_ci_hi - d.rel_wape_improvement) * 100],
                fmt="none", ecolor="#444", capsize=2, lw=1.1)
    for yi, r in zip(y, d.itertuples()):
        ax.scatter(r.rel_wape_improvement * 100, yi, color=FAM_COLOR[str(r.family)], s=55, zorder=3,
                   marker="D" if r.significant else "o", edgecolor="black" if r.significant else "white")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlim(left=max(ax.get_xlim()[0], -110))
    ax.set_yticks(y); ax.set_yticklabels([lab(m) for m in d.model])
    ref = d.reference_model.iloc[0]
    ax.set_xlabel(f"relative WAPE improvement vs {lab(ref)} (%) - positive = better; 95% cluster-bootstrap CI; diamond = significant after Holm")
    ax.set_title(f"Confidence intervals vs dev-selected baseline - {exp}")
    _save(fig, out, "09_confidence_intervals.png")


def error_distribution(df, out, group, exp, fms, ref, H):
    d = df[(df.group == group) & (df.experiment == exp)]
    if ref not in set(d.model):
        return
    r = d[d.model == ref].set_index("series_id")
    rerr = pd.Series(np.abs(r[[f"f{h}" for h in range(1, H + 1)]].to_numpy() - r[[f"y{h}" for h in range(1, H + 1)]].to_numpy()).mean(axis=1), index=r.index)
    fig, axes = plt.subplots(1, len(fms), figsize=(3.7 * len(fms), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, fms):
        x = d[d.model == m].set_index("series_id")
        e = pd.Series(np.abs(x[[f"f{h}" for h in range(1, H + 1)]].to_numpy() - x[[f"y{h}" for h in range(1, H + 1)]].to_numpy()).mean(axis=1), index=x.index)
        diff = (e - rerr.reindex(e.index)).dropna()
        lim = max(abs(diff).max(), 1.0)
        edges = np.sign(np.linspace(-1, 1, 41)) * (np.expm1(np.abs(np.linspace(-1, 1, 41)) * np.log1p(lim)))
        ax.hist(diff, bins=edges, color=FAM_COLOR["foundation"], alpha=0.85, edgecolor="white")
        ax.set_xscale("symlog", linthresh=1.0)
        ax.axvline(0, color="black", lw=1); ax.axvline(diff.mean(), color="#0072B2", lw=1.5, ls="--")
        ax.set_title(f"{lab(m)}\nwins {np.mean(diff < 0) * 100:.0f}% | median {diff.median():+.2f} | mean {diff.mean():+.2f}", fontsize=9)
        ax.set_xlabel("per-product MAE: model - baseline (symlog axis)")
    axes[0].set_ylabel("products")
    fig.suptitle(f"Foundation model vs {lab(ref)}: paired error difference - {exp} (left of 0 = model better)", fontweight="bold", y=1.03)
    _save(fig, out, "10_error_distribution_fm_vs_baseline.png")


def worked_examples(df, out, group, exp, fm, ref, ml, H):
    d = df[(df.group == group) & (df.experiment == exp)]
    ctx_len = int(d.iloc[0].origin) if "origin" in d else None
    piv = {m: d[d.model == m].set_index("series_id") for m in (fm, ref, ml)}
    err = {m: pd.Series(np.abs(p[[f"f{h}" for h in range(1, H + 1)]].to_numpy() - p[[f"y{h}" for h in range(1, H + 1)]].to_numpy()).mean(axis=1), index=p.index) for m, p in piv.items()}
    gap = (err[ref] - err[fm]).dropna().sort_values()           # >0: FM better than baseline
    picks = [("Foundation model wins most", gap.index[-1]), ("Baseline wins most", gap.index[0]),
             ("Typical case (median gap)", gap.index[len(gap) // 2])]
    for i, (title, sid) in enumerate(picks, 1):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        row = piv[fm].loc[sid]
        c = int(row.context_len) if "context_len" in row else None
        ctxs = _context_from(df, group, exp, sid)
        xs_c = np.arange(-len(ctxs), 0); xs_f = np.arange(0, H)
        ax.plot(xs_c, ctxs, "o-", color="black", label="observed history")
        ax.plot(xs_f, [row[f"y{h}"] for h in range(1, H + 1)], "o--", color="black", mfc="white", label="actual (hidden at forecast time)")
        for m, col in ((fm, FAM_COLOR["foundation"]), (ref, FAM_COLOR["baseline"]), (ml, FAM_COLOR["ml"])):
            r = piv[m].loc[sid]
            ax.plot(xs_f, [r[f"f{h}"] for h in range(1, H + 1)], "s-", color=col, label=f"{lab(m)} (MAE {err[m][sid]:.2f})")
        if "q10_1" in row and not np.isnan(row.q10_1):
            ax.fill_between(xs_f, [row[f"q10_{h}"] for h in range(1, H + 1)], [row[f"q90_{h}"] for h in range(1, H + 1)],
                            color=FAM_COLOR["foundation"], alpha=0.18, label=f"{lab(fm)} 80% interval")
        ax.axvline(-0.5, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("weeks relative to forecast origin"); ax.set_ylabel("units / week")
        ax.set_title(f"Worked example {i}: {title}\n{sid} ({row.cat_id}), {exp}", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, out, f"11_worked_example_{i}.png")


_CTX_CACHE: dict = {}


def set_contexts(mapping):
    _CTX_CACHE.clear(); _CTX_CACHE.update(mapping)


def _context_from(df, group, exp, sid):
    return _CTX_CACHE[(group, exp, sid)]


def interactive(lb, probe, out, group, exp):
    import plotly.express as px
    d = lb[(lb.group == group) & (lb.experiment == exp)].copy()
    d["model_label"] = d.model.map(lab); d["family"] = d.family.astype(str)
    fig = px.bar(d.sort_values("wape"), x="wape", y="model_label", color="family", orientation="h",
                 color_discrete_map=FAM_COLOR, error_x=d.sort_values("wape").wape_ci_hi - d.sort_values("wape").wape,
                 error_x_minus=d.sort_values("wape").wape - d.sort_values("wape").wape_ci_lo,
                 title=f"Leaderboard {exp} (WAPE, 95% CI)", labels={"wape": "WAPE", "model_label": ""})
    fig.update_layout(yaxis={"categoryorder": "total descending"}); fig.write_html(out / "leaderboard_interactive.html", include_plotlyjs="cdn")
    if probe is not None and len(probe):
        m = d.merge(probe[(probe.group == group) & (probe.status == "ok")][["model", "median_ms", "peak_rss_mb"]], on="model")
        if len(m):
            f2 = px.scatter(m, x="median_ms", y="wape", color="family", text="model_label", size="peak_rss_mb", log_x=True,
                            color_discrete_map=FAM_COLOR, title=f"Accuracy vs latency (bubble = peak RSS) - {exp}")
            f2.update_traces(textposition="top center"); f2.write_html(out / "accuracy_vs_latency_interactive.html", include_plotlyjs="cdn")
