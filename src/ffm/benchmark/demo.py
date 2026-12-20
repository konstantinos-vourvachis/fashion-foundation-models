"""``make demo``: end-to-end run on SYNTHETIC fashion-style lifecycles. No downloads, no pretrained models.

The synthetic generator is a demonstration device only; its numbers are never reported as benchmark results.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .runner import load_config, run_benchmark


def run_demo(config: str = "configs/smoke.yaml") -> None:
    from ..evaluation.report import evaluate_all
    cfg = load_config(config)
    print("=== SYNTHETIC DEMONSTRATION (not a real-world result) ===")
    run_benchmark(cfg, use_mlflow=False, log=lambda *_: None)
    lb, _ = evaluate_all(cfg, log=lambda *_: None)
    d = lb[(lb.group == "lifecycle12") & (lb.experiment == "C")][["model", "family", "wape", "mae", "rank_wape"]].sort_values("rank_wape")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nreports + figures: {Path(cfg['reports_dir']).resolve()}")
