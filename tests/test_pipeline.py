"""Reproducible evaluation, resumability and end-to-end smoke execution on the synthetic fixture."""
import json
import time

import numpy as np
import pandas as pd
import yaml

from ffm.benchmark import runner
from ffm.cli import main as cli_main


def _cfg(tmp, name):
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    cfg["artifacts_dir"] = str(tmp / name); cfg["reports_dir"] = str(tmp / name / "reports")
    return cfg


def _preds(art):
    return pd.concat([pd.read_parquet(p) for p in sorted((art / "cache").glob("*.parquet"))]).sort_values(["model", "experiment", "series_id"]).reset_index(drop=True)


def test_reproducible_and_resumable(tmp_path):
    a = _cfg(tmp_path, "a"); runner.run_benchmark(a, use_mlflow=False, log=lambda *_: None)
    b = _cfg(tmp_path, "b"); runner.run_benchmark(b, use_mlflow=False, log=lambda *_: None)
    pa, pb = _preds(tmp_path / "a"), _preds(tmp_path / "b")
    assert len(pa) == len(pb) > 0
    f = [c for c in pa.columns if c.startswith("f")]
    np.testing.assert_allclose(pa[f].to_numpy(float), pb[f].to_numpy(float), rtol=1e-5, atol=1e-5)   # same seed => same forecasts
    # resume: nothing is recomputed, cache files untouched
    stamps = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "a" / "cache").iterdir()}
    time.sleep(0.05)
    runner.run_benchmark(a, use_mlflow=False, log=lambda *_: None)
    assert stamps == {p.name: p.stat().st_mtime_ns for p in (tmp_path / "a" / "cache").iterdir()}


def test_end_to_end_smoke_and_reports(tmp_path):
    from ffm.evaluation.report import evaluate_all
    cfg = _cfg(tmp_path, "e2e")
    runner.run_benchmark(cfg, use_mlflow=False, log=lambda *_: None)
    lb, comps = evaluate_all(cfg, log=lambda *_: None)
    out = tmp_path / "e2e" / "reports"
    for f in ("metrics.json", "model_leaderboard.csv", "context_length_experiments.csv", "fixed_origin_results.csv",
              "statistical_comparisons.csv", "predictions.csv", "model_failures.csv", "run_manifest.json"):
        assert (out / f).exists(), f
    assert list((out / "figures").glob("*.png"))
    assert {"A", "B", "C", "F2", "Z0"} <= set(lb.experiment)
    # zero-history: only the category lifecycle curve can forecast it
    assert set(lb[lb.experiment == "Z0"].model) == {"category_lifecycle"}
    z = pd.read_csv(out / "model_failures.csv"); assert (z.kind == "not_applicable").any()
    assert json.load(open(out / "metrics.json"))["leaderboard"]["lifecycle12"]["C"]["models"]
    assert comps.significant.dtype == bool


def test_cli_demo_command_is_wired():
    assert callable(cli_main)
