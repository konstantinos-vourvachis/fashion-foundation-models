"""``ffm-forecast``: forecast a single series from the command line."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ffm-forecast", description="Forecast one demand series (weekly units).")
    ap.add_argument("--series", help="comma-separated history, e.g. 3,5,4,6,2,7,5,8")
    ap.add_argument("--csv", help="CSV file with the history; use --column to pick the column")
    ap.add_argument("--column", default=None)
    ap.add_argument("--model", default="moving_average_4")
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--missing", default="error", choices=["error", "drop_leading", "zero", "linear"])
    ap.add_argument("--list-models", action="store_true")
    a = ap.parse_args(argv)
    from .forecast import available_models, forecast_series
    if a.list_models:
        print("\n".join(sorted(available_models()))); return 0
    if a.csv:
        import pandas as pd
        d = pd.read_csv(a.csv)
        vals = d[a.column or d.columns[-1]].to_numpy(float)
    elif a.series:
        vals = [float("nan") if t.strip().lower() in ("", "nan") else float(t) for t in a.series.split(",")]
    else:
        ap.error("give --series or --csv")
    try:
        print(json.dumps(forecast_series(vals, a.model, a.horizon, a.missing), indent=2))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
