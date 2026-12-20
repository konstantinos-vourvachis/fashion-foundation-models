"""Resumable benchmark runner.

Unit of work = (group, experiment, model). Each unit is cached under
``<artifacts_dir>/cache/<key>.{parquet,json}``; the key hashes the model config + pinned revision,
dataset version, experiment definition, seed and cohort settings, so a completed unit is never
recomputed unless something that could change its result changed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data import m5
from ..data.schema import ContextBatch, validate_series
from ..data.synthetic import make_synthetic_launches
from ..data.windows import build_eval_windows, build_train_windows
from ..evaluation.metrics import summarize
from ..models.base import clip_nonneg, ForecastResult
from ..models.baselines import CategoryLifecycle
from ..models.foundation import FoundationForecaster, ModelUnavailable
from ..models.registry import build_model
from .hardware import hardware_info
from .tracking import Tracker

POOLED = {"lightgbm", "lstm", "nbeats"}
CODE_VERSION = "1"


def load_config(path) -> dict:
    return yaml.safe_load(open(path))


def load_dataset(cfg) -> tuple[pd.DataFrame, np.ndarray, str]:
    d = cfg["data"]
    if d.get("source") == "synthetic":
        W = max(g["lifecycle_weeks"] for g in cfg["groups"].values())
        n = d["n_dev"] + d["n_eval"]
        meta, Y = make_synthetic_launches(n, W, cfg["seed"])
        meta["item_id"] = meta.series_id
        meta["launch_idx"] = np.where(np.arange(n) < d["n_dev"], 0, 10_000)   # dev strictly "earlier"
        meta["n_weeks"] = W
        return meta, Y.astype(np.float32), f"SYNTHETIC(seed={cfg['seed']},n={n})"
    raw = m5.ensure_raw(d["raw_dir"])
    meta, Y = m5.build_launch_table(raw, d["processed_dir"])
    return meta, Y, m5.data_version()


def _cohorts(cfg, meta, lifecycle_weeks):
    d = cfg["data"]
    if d.get("source") == "synthetic":
        dev = np.arange(d["n_dev"]); ev = np.arange(d["n_dev"], d["n_dev"] + d["n_eval"])
        return dev, ev
    return m5.select_cohorts(meta, lifecycle_weeks=lifecycle_weeks, cutoff=d["cutoff_week"],
                             n_dev=d["n_dev"], n_eval=d["n_eval"], seed=cfg["seed"])


def unit_key(cfg, dv, group, exp, model_cfg) -> str:
    blob = json.dumps({"dv": dv, "group": group, "exp": exp, "model": model_cfg, "seed": cfg["seed"],
                       "threads": cfg["threads"], "bs": cfg["batch_size"], "data": cfg["data"],
                       "lw": cfg["groups"][group]["lifecycle_weeks"], "code": CODE_VERSION}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _slice(batch: ContextBatch, sl) -> ContextBatch:
    return ContextBatch(batch.contexts[sl], batch.ages[sl], batch.categories[sl], batch.horizon)


def predict_batched(model, batch: ContextBatch, bs: int) -> ForecastResult:
    n, h = len(batch), batch.horizon
    point = np.full((n, h), np.nan)
    quants: dict = {}
    status = ["ok"] * n

    def put(i0, res):
        point[i0:i0 + len(res.point)] = res.point
        for q, v in res.quantiles.items():
            quants.setdefault(q, np.full((n, h), np.nan))[i0:i0 + len(v)] = v
        status[i0:i0 + len(res.point)] = res.status

    for i in range(0, n, bs):
        sl = slice(i, min(i + bs, n))
        try:
            put(i, model.predict(_slice(batch, sl)))
        except Exception:
            for j in range(sl.start, sl.stop):          # isolate the offending series
                try:
                    put(j, model.predict(_slice(batch, slice(j, j + 1))))
                except Exception as e:
                    status[j] = f"failed:{type(e).__name__}:{str(e)[:100]}"
    nonfinite = ~np.isfinite(point).all(axis=1)
    for j in np.flatnonzero(nonfinite):
        if not status[j].startswith("failed"):
            status[j] = "failed:non_finite_forecast"
        point[j] = np.nan
    return ForecastResult(point, quants, status)


def prepare_group(cfg, gname, meta, Y):
    g = cfg["groups"][gname]
    W, H = g["lifecycle_weeks"], cfg["horizon"]
    dev, ev = _cohorts(cfg, meta, W)
    dev_mat, ev_mat = Y[dev][:, :W].astype(float), Y[ev][:, :W].astype(float)
    assert not np.isnan(dev_mat).any() and not np.isnan(ev_mat).any(), "cohort contains unobserved weeks"
    ev_meta = meta.iloc[ev].reset_index(drop=True)
    dev_cats = meta.iloc[dev].cat_id.tolist()
    windows = {}
    for e in g["experiments"]:
        w = build_eval_windows(e["name"], ev_meta.series_id, ev_mat, ev_meta.cat_id,
                               origin=e["origin"], context_len=e["context"], horizon=H)
        for c in w.contexts:
            validate_series(c, name=f"{e['name']} context")
        windows[e["name"]] = w
    return dict(W=W, H=H, dev_mat=dev_mat, dev_cats=dev_cats, ev_meta=ev_meta, windows=windows,
                dev_ids=meta.iloc[dev].series_id.tolist(), exps=g["experiments"],
                cohorts=m5.cohort_summary(meta, dev, ev) if cfg["data"].get("source") != "synthetic" else {})


def _write_unit(cdir: Path, key: str, meta_json: dict, df: pd.DataFrame | None):
    if df is not None:
        df.to_parquet(cdir / f"{key}.parquet")
    (cdir / f"{key}.json").write_text(json.dumps(meta_json, indent=1, default=str))


def _pred_frame(w, res: ForecastResult, model: str) -> pd.DataFrame:
    H = w.horizon
    d = {"experiment": w.experiment, "model": model, "series_id": w.series_ids, "status": res.status}
    for h in range(H):
        d[f"f{h + 1}"] = res.point[:, h]
        for q, lab in ((0.1, "q10"), (0.9, "q90")):
            if q in res.quantiles:
                d[f"{lab}_{h + 1}"] = res.quantiles[q][:, h]
    return pd.DataFrame(d)


def run_benchmark(cfg: dict, groups: list | None = None, only_models: list | None = None,
                  use_mlflow: bool = True, log=print) -> dict:
    art = Path(cfg["artifacts_dir"]); cdir = art / "cache"; cdir.mkdir(parents=True, exist_ok=True)
    (art / "models").mkdir(exist_ok=True)
    meta, Y, dv = load_dataset(cfg)
    hw = hardware_info(cfg["threads"])
    uri = cfg["tracking"].get("mlflow_uri") if use_mlflow else None
    tracker = Tracker(uri, f"ffm/{cfg['name']}")
    summary = {"data_version": dv, "hardware": hw, "groups": {}}
    H, T, bs = cfg["horizon"], cfg["threads"], cfg["batch_size"]

    for gname in (groups or list(cfg["groups"])):
        P = prepare_group(cfg, gname, meta, Y)
        gdir = art / gname; gdir.mkdir(exist_ok=True)
        # ground truth is persisted for the evaluation stage only
        tg = pd.concat([pd.DataFrame({"experiment": n, "series_id": w.series_ids, "cat_id": w.categories,
                                      **{f"y{h + 1}": w.targets[:, h] for h in range(H)},
                                      "context_mean": [c.mean() if len(c) else np.nan for c in w.contexts],
                                      "context_cv": [(c.std() / c.mean()) if len(c) > 1 and c.mean() > 0 else np.nan for c in w.contexts],
                                      "context_zeros": [int((c == 0).sum()) for c in w.contexts],
                                      "context_all_zero": [bool(len(c) > 0 and (c == 0).all()) for c in w.contexts]})
                        for n, w in P["windows"].items()])
        tg = tg.merge(P["ev_meta"][["series_id", "item_id", "store_id", "dept_id", "launch_idx"]]
                      if "store_id" in P["ev_meta"] else P["ev_meta"][["series_id", "item_id"]], on="series_id", how="left")
        tg.to_parquet(gdir / "targets.parquet")
        summary["groups"][gname] = {"n_dev": len(P["dev_ids"]), "n_eval": len(P["ev_meta"]), "cohorts": P["cohorts"]}
        log(f"[{gname}] dev={len(P['dev_ids'])} eval={len(P['ev_meta'])}")

        for spec in cfg["models"]:
            if only_models and spec.get("name", spec["kind"]) not in only_models and spec["kind"] not in only_models:
                continue
            kind = spec["kind"]
            probe = build_model(spec, 8, H, T, cfg["seed"]) if kind not in POOLED else None
            mname = probe.name if probe is not None else {"lightgbm": "lightgbm_lags", "lstm": "lstm_pooled", "nbeats": "nbeats"}[kind]
            if kind == "seasonal_naive" and gname == "lifecycle12":
                pass                                   # runs; recorded as not-applicable per experiment
            pending = []
            for e in P["exps"]:
                mc = {"spec": spec, "ctx": e["context"]}
                key = unit_key(cfg, dv, gname, e, mc)
                if (cdir / f"{key}.json").exists():
                    ej = json.loads((cdir / f"{key}.json").read_text())
                    if ej.get("status") == "ok":
                        tracker.log_unit(gname, e["name"], mname, key, ej.get("params", {}), ej.get("metrics", {}),
                                         str(cdir / f"{key}.parquet"))
                    continue
                pending.append((e, key))
            if not pending:
                log(f"  {mname}: all {len(P['exps'])} units cached"); continue
            log(f"  {mname}: {len(pending)} pending")

            instances, fit_s, load_s, unavailable = {}, {}, None, None
            if kind in ("chronos", "timesfm"):
                m = build_model(spec, 8, H, T, cfg["seed"])
                t0 = time.perf_counter()
                try:
                    m.load(); load_s = time.perf_counter() - t0; instances["*"] = m
                except ModelUnavailable as ex:
                    unavailable = str(ex)
                except Exception as ex:
                    unavailable = f"{type(ex).__name__}: {str(ex)[:300]}"
            elif kind == "category_lifecycle":
                m = build_model({**spec, "lifecycle_weeks": P["W"]}, 8, H, T, cfg["seed"]); m.fit_matrix(P["dev_mat"], P["dev_cats"]); instances["*"] = m
            elif kind in POOLED:
                for c in sorted({e["context"] for e, _ in pending if e["context"] > 0}):
                    m = build_model(spec, c, H, T, cfg["seed"])
                    tw = build_train_windows(P["dev_mat"], P["dev_cats"], context_len=c, horizon=H,
                                             lifecycle_weeks=P["W"], max_windows=80_000, seed=cfg["seed"])
                    t0 = time.perf_counter(); m.fit(tw); fit_s[c] = time.perf_counter() - t0
                    if hasattr(m, "save"):
                        m.save(art / "models" / f"{gname}_{mname}_c{c}.{'pkl' if kind == 'lightgbm' else 'pt'}")
                    instances[c] = m
                    log(f"    fitted {mname} c={c} on {len(tw)} windows in {fit_s[c]:.1f}s")
            else:
                instances["*"] = probe

            for e, key in pending:
                w = P["windows"][e["name"]]
                base = {"model": mname, "kind": kind, "group": gname, "experiment": e["name"], "context": e["context"],
                        "origin": e["origin"], "exp_kind": e["kind"], "horizon": H, "key": key,
                        "revision": spec.get("revision", "n/a"), "config": spec}
                if unavailable:
                    _write_unit(cdir, key, {**base, "status": "unavailable", "reason": unavailable}, None); continue
                inst = instances.get("*") or instances.get(e["context"])
                if e["context"] == 0 and kind != "category_lifecycle":
                    _write_unit(cdir, key, {**base, "status": "not_applicable",
                                            "reason": "zero history: model must condition on >= 1 observed week; forecast undefined"}, None); continue
                if inst is None:
                    _write_unit(cdir, key, {**base, "status": "not_applicable", "reason": "no fitted instance for this context"}, None); continue
                ok, why = inst.applicable(e["context"], H)
                if not ok:
                    _write_unit(cdir, key, {**base, "status": "not_applicable", "reason": why}, None); continue
                t0 = time.perf_counter()
                res = clip_nonneg(predict_batched(inst, w.to_context_batch(), bs))
                dt = time.perf_counter() - t0
                good = np.array([not s.startswith("failed") for s in res.status])
                metrics = {}
                if good.any():
                    metrics = summarize(w.targets[good], res.point[good], {q: v[good] for q, v in res.quantiles.items()} or None)
                metrics.update({"predict_wall_s": dt, "n_failed": int((~good).sum())})
                params = {"model": mname, "revision": base["revision"], "dataset_version": dv, "context_len": e["context"],
                          "horizon": H, "seed": cfg["seed"], "threads": T, "batch_size": bs, "cpu": hw["cpu_model"],
                          "config": json.dumps(spec, default=str), "experiment": e["name"], "group": gname}
                meta_json = {**base, "status": "ok", "params": params, "metrics": metrics, "predict_wall_s": dt,
                             "load_s": load_s, "fit_s": fit_s.get(e["context"]), "n_params": getattr(inst, "param_count", None) or
                             (inst.n_params() if hasattr(inst, "n_params") and inst.net is not None else None),
                             "storage_bytes": inst.storage_bytes(), "n_series": len(w),
                             "n_failed": int((~good).sum())}
                df = _pred_frame(w, res, mname)
                _write_unit(cdir, key, meta_json, df)
                tracker.log_unit(gname, e["name"], mname, key, params, metrics, str(cdir / f"{key}.parquet"))
                log(f"    {e['name']:>5} {mname:<20} MAE={metrics.get('mae', float('nan')):.3f} "
                    f"WAPE={metrics.get('wape', float('nan')):.3f} failed={meta_json['n_failed']} ({dt:.1f}s)")
            # free big models before the next one
            instances.clear()
        # ---- dev-cohort baseline selection (no evaluation-cohort information) -----------------
        _dev_baseline_selection(cfg, P, gname, gdir)
    (art / "run_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def _dev_baseline_selection(cfg, P, gname, gdir: Path):
    """Pick, per experiment, the best simple baseline by WAPE on held-out *development* products."""
    nval = cfg["data"]["n_dev_val"]
    H = P["H"]
    val, fit = P["dev_mat"][:nval], P["dev_mat"][nval:]
    vcats, fcats = P["dev_cats"][:nval], P["dev_cats"][nval:]
    rows = []
    base_specs = [s for s in cfg["models"] if s["kind"] in ("last_value", "historical_mean", "moving_average", "seasonal_naive", "category_lifecycle")]
    for e in P["exps"]:
        w = build_eval_windows(e["name"], range(len(val)), val, vcats, origin=e["origin"], context_len=e["context"], horizon=H)
        for s in base_specs:
            m = build_model({**s, "lifecycle_weeks": P["W"]}, e["context"], H, 1, cfg["seed"])
            if isinstance(m, CategoryLifecycle):
                m.fit_matrix(fit, fcats)
            ok, _ = m.applicable(e["context"], H)
            if not ok or (e["context"] == 0 and not isinstance(m, CategoryLifecycle)):
                continue
            r = clip_nonneg(m.predict(w.to_context_batch()))
            rows.append({"experiment": e["name"], "model": m.name, "dev_wape": summarize(w.targets, r.point)["wape"]})
    pd.DataFrame(rows).to_csv(gdir / "dev_baseline_selection.csv", index=False)
