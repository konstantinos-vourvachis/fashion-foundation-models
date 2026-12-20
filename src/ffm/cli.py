"""``ffm`` command line: data | run | probe | evaluate | demo."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ffm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data", help="download + build the launch-aligned M5 table (outside Git)")
    p.add_argument("--config", default="configs/benchmark.yaml")
    p = sub.add_parser("run", help="run (or resume) the benchmark")
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--group", action="append"); p.add_argument("--model", action="append")
    p.add_argument("--no-mlflow", action="store_true")
    p = sub.add_parser("probe", help="latency / memory / storage probes (fresh subprocess per model)")
    p.add_argument("--config", default="configs/benchmark.yaml"); p.add_argument("--model", action="append")
    p = sub.add_parser("evaluate", help="metrics, statistics, figures and report tables from cached results")
    p.add_argument("--config", default="configs/benchmark.yaml")
    p = sub.add_parser("demo", help="synthetic end-to-end demonstration (no downloads)")
    a = ap.parse_args(argv)

    from .benchmark.runner import load_config, load_dataset, run_benchmark
    if a.cmd == "data":
        cfg = load_config(a.config); meta, Y, dv = load_dataset(cfg)
        print(f"{dv}: {len(meta)} launch series, matrix {Y.shape}")
    elif a.cmd == "run":
        run_benchmark(load_config(a.config), a.group, a.model, use_mlflow=not a.no_mlflow)
    elif a.cmd == "probe":
        from .benchmark.probe import run_probes
        run_probes(load_config(a.config), a.model, a.config)
    elif a.cmd == "evaluate":
        from .evaluation.report import evaluate_all
        evaluate_all(load_config(a.config))
    elif a.cmd == "demo":
        from .benchmark.demo import run_demo
        run_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
