"""Latency / memory / storage probes. Every (model, context) runs in a *fresh subprocess* so that
peak RSS and cold-start load time are not polluted by other models.

Definitions (all measured on the same machine, same thread budget, no other load by this project):
  import_s        python imports of the model stack (torch, chronos, ...), fresh process
  load_s          weights -> memory from the *local* cache, fresh process (OS page cache may be warm,
                  so this is "cold process", not "cold disk"; first-ever download time is logged separately)
  first_call_ms   first inference after load (includes lazy init / kernel warm-up)
  median/p95_ms   warm single-series inference (batch size 1), 100 calls over distinct eval series
  batch_ms_per_series  warm amortised cost at batch size 32
  peak_rss_mb     VmHWM (peak resident set) of the whole process; *_over_import isolates the model's share
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROBE_CONTEXTS = {"lifecycle12": ("C", 8), "long56": ("LH52", 52)}


def _status_kb(field: str) -> float:
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def worker(config: str, model: str, group: str, context: int, n_calls: int = 100, batch: int = 32):
    t_imp = time.perf_counter()
    rss0 = _status_kb("VmRSS")
    from ..models.registry import build_model
    from .runner import load_config, load_dataset, prepare_group
    cfg = load_config(config)
    T, H = cfg["threads"], cfg["horizon"]
    spec = next(s for s in cfg["models"] if s.get("name", s["kind"]) == model)
    kind = spec["kind"]
    if kind in ("lstm", "nbeats", "chronos", "timesfm"):      # only torch-based models pay the torch import
        import torch
        torch.set_num_threads(T)
    import_s = time.perf_counter() - t_imp
    meta, Y, dv = load_dataset(cfg)
    P = prepare_group(cfg, group, meta, Y)
    exp = PROBE_CONTEXTS[group][0]
    w = P["windows"][exp]
    batch_all = w.to_context_batch()
    rss_import = _status_kb("VmRSS")
    t0 = time.perf_counter()
    storage = 0
    art = Path(cfg["artifacts_dir"]) / "models"
    if kind in ("lightgbm", "lstm", "nbeats"):
        inst = build_model(spec, context, H, T, cfg["seed"])
        f = art / f"{group}_{ {'lightgbm': 'lightgbm_lags', 'lstm': 'lstm_pooled', 'nbeats': 'nbeats'}[kind] }_c{context}.{'pkl' if kind == 'lightgbm' else 'pt'}"
        inst.load(f)
        storage = f.stat().st_size
    elif kind == "category_lifecycle":
        inst = build_model({**spec, "lifecycle_weeks": P["W"]}, context, H, T, cfg["seed"]); inst.fit_matrix(P["dev_mat"], P["dev_cats"])
    else:
        inst = build_model(spec, context, H, T, cfg["seed"])
        if kind in ("chronos", "timesfm"):
            inst.load(); storage = inst.storage_bytes()
    load_s = time.perf_counter() - t0
    rss_load = _status_kb("VmRSS")
    ok, why = inst.applicable(context, H)
    if not ok:
        print(json.dumps({"model": inst.name, "context": context, "group": group, "status": "not_applicable", "reason": why})); return
    from ..data.schema import ContextBatch

    def sl(i, j):
        return ContextBatch(batch_all.contexts[i:j], batch_all.ages[i:j], batch_all.categories[i:j], batch_all.horizon)
    n = len(batch_all)
    t0 = time.perf_counter(); inst.predict(sl(0, 1)); first_ms = (time.perf_counter() - t0) * 1e3
    lat = []
    for k in range(n_calls):
        i = k % n
        t0 = time.perf_counter(); inst.predict(sl(i, i + 1)); lat.append((time.perf_counter() - t0) * 1e3)
    b = min(batch, n)
    bl = []
    for k in range(10):
        t0 = time.perf_counter(); inst.predict(sl(0, b)); bl.append((time.perf_counter() - t0) * 1e3 / b)
    print(json.dumps({
        "model": inst.name, "family": inst.family, "group": group, "context": context, "status": "ok",
        "threads": T if kind not in ("ets", "arima", "croston_sba", "last_value", "historical_mean", "moving_average",
                                     "seasonal_naive", "category_lifecycle") else 1,
        "batch_size_single": 1, "batch_size_amortised": b, "n_calls": n_calls, "import_s": import_s, "load_s": load_s,
        "first_call_ms": first_ms, "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
        "batch_ms_per_series": float(np.median(bl)),
        "rss_start_mb": rss0, "rss_after_import_mb": rss_import, "rss_after_load_mb": rss_load,
        "peak_rss_mb": _status_kb("VmHWM"), "storage_bytes": storage,
        "n_params": getattr(inst, "param_count", None) or (inst.n_params() if hasattr(inst, "n_params") and getattr(inst, "net", None) is not None else None),
    }))


def run_probes(cfg: dict, only: list | None = None, config_path: str = "configs/benchmark.yaml", log=print):
    rows = []
    art = Path(cfg["artifacts_dir"]); out = Path(cfg["reports_dir"]); out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(cfg["threads"]), "MKL_NUM_THREADS": str(cfg["threads"]),
           "TOKENIZERS_PARALLELISM": "false"}
    for spec in cfg["models"]:
        name = spec.get("name", spec["kind"])
        if only and name not in only:
            continue
        for group, (_, ctx) in PROBE_CONTEXTS.items():
            if group not in cfg["groups"]:
                continue
            cmd = [sys.executable, "-I", "-m", "ffm.benchmark.probe", "--worker", "--config", config_path,
                   "--model", name, "--group", group, "--context", str(ctx)]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if r.returncode != 0 or not line:
                rows.append({"model": name, "group": group, "context": ctx, "status": "failed",
                             "reason": (r.stderr.strip().splitlines() or ["?"])[-1][:300]})
                log(f"  probe {name} c={ctx}: FAILED {rows[-1]['reason']}"); continue
            d = json.loads(line[-1]); rows.append(d)
            log(f"  probe {name:<20} c={ctx:<3} {d.get('status')} median={d.get('median_ms', float('nan')):.2f}ms "
                f"p95={d.get('p95_ms', float('nan')):.2f}ms peak={d.get('peak_rss_mb', float('nan')):.0f}MB")
    df = pd.DataFrame(rows)
    df.to_json(art / "probe_raw.json", orient="records", indent=1)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--config"); ap.add_argument("--model")
    ap.add_argument("--group"); ap.add_argument("--context", type=int)
    a = ap.parse_args()
    if a.worker:
        worker(a.config, a.model, a.group, a.context)
