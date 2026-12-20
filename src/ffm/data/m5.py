"""M5 Forecasting (Walmart) -> launch-aligned weekly new-product series.

Source: Zenodo record 12636070 (CC-BY-4.0), a mirror of the Kaggle M5 Accuracy data.
This is *retail* data (FOODS / HOUSEHOLD / HOBBIES), **not fashion**. A product "launch"
is defined as the first week in which an item-store pair has a price in ``sell_prices``;
pairs that already had a price in the very first calendar week are left-censored and are
excluded as launches (their true launch date is unknown). Eligibility never looks at sales
values after the forecast origin.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ZENODO_URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
ZIP_SHA256 = "0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5"
PROCESSING_VERSION = "launch-v1"
NEEDED = ("calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw(raw_dir: str | Path, download: bool = True) -> Path:
    """Make sure the three M5 CSVs exist under ``raw_dir`` (outside Git). Verifies the zip hash."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / n).exists() for n in NEEDED):
        return raw
    zp = raw / "m5-forecasting-accuracy.zip"
    if not zp.exists():
        if not download:
            raise FileNotFoundError(f"M5 files missing in {raw}; run `ffm data` to download them")
        urllib.request.urlretrieve(ZENODO_URL, zp)
    digest = _sha256(zp)
    if digest != ZIP_SHA256:
        raise RuntimeError(f"M5 zip hash mismatch: {digest} != {ZIP_SHA256}")
    with zipfile.ZipFile(zp) as z:
        for n in NEEDED:
            z.extract(n, raw)
    return raw


def data_version() -> str:
    return f"m5-zenodo-12636070@{ZIP_SHA256[:12]}/{PROCESSING_VERSION}"


def build_launch_table(raw_dir: str | Path, out_dir: str | Path, force: bool = False):
    """Return (meta DataFrame, Y float32 matrix [n, T]) of launch-aligned weekly units.

    Y[i, k] = units sold in week k after the launch of series i (NaN = beyond data end).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp, yp = out / "launch_meta.parquet", out / "launch_matrix.npy"
    if mp.exists() and yp.exists() and not force:
        return pd.read_parquet(mp), np.load(yp)
    raw = Path(raw_dir)
    cal = pd.read_csv(raw / "calendar.csv")
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    dcols = [c for c in sales.columns if c.startswith("d_")]
    cal = cal.iloc[: len(dcols)]
    counts = cal.wm_yr_wk.value_counts()
    weeks = [w for w in pd.unique(cal.wm_yr_wk) if counts[w] == 7]   # only complete weeks
    widx = {w: i for i, w in enumerate(weeks)}
    T = len(weeks)
    daily = sales[dcols].to_numpy(dtype=np.float32)[:, : 7 * T]
    weekly = daily.reshape(len(sales), T, 7).sum(axis=2)

    prices = pd.read_csv(raw / "sell_prices.csv", usecols=["store_id", "item_id", "wm_yr_wk"])
    first = prices.groupby(["store_id", "item_id"]).wm_yr_wk.min().rename("first_price_wk").reset_index()
    meta = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].merge(
        first, on=["store_id", "item_id"], how="left")
    meta["launch_idx"] = meta.first_price_wk.map(widx)
    keep = meta.launch_idx.notna() & (meta.launch_idx > 0)       # drop left-censored + partial-week launches
    meta = meta[keep].reset_index(drop=True)
    meta["launch_idx"] = meta.launch_idx.astype(int)
    rows = np.flatnonzero(keep.to_numpy())
    Y = np.full((len(meta), T), np.nan, dtype=np.float32)
    for j, (r, L) in enumerate(zip(rows, meta.launch_idx.to_numpy())):
        Y[j, : T - L] = weekly[r, L:]
    meta["series_id"] = meta["id"].str.replace("_evaluation", "", regex=False)
    meta["n_weeks"] = (T - meta.launch_idx).astype(int)
    meta["total_weeks_in_data"] = T
    meta.drop(columns=["id"]).to_parquet(mp)
    np.save(yp, Y)
    return pd.read_parquet(mp), Y


def hash_rank(series_id: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{series_id}".encode()).digest()[:8], "big")


def select_cohorts(meta: pd.DataFrame, *, lifecycle_weeks: int, cutoff: int, n_dev: int,
                   n_eval: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Chronological, deterministic cohort split.

    dev  : whole lifecycle (``lifecycle_weeks``) finished before ``cutoff``  -> launch + W <= cutoff
    eval : launched at or after ``cutoff`` and a full lifecycle is observed  -> launch >= cutoff
    Samples are the first ``n`` series by SHA-256 rank of (seed, series_id): nested and reproducible.
    Returns row indices into ``meta``.
    """
    L = meta.launch_idx.to_numpy()
    have = meta.n_weeks.to_numpy() >= lifecycle_weeks
    dev = np.flatnonzero(have & (L + lifecycle_weeks <= cutoff))
    ev = np.flatnonzero(have & (L >= cutoff))
    rank = np.array([hash_rank(s, seed) for s in meta.series_id])
    dev = dev[np.argsort(rank[dev], kind="stable")][:n_dev]
    ev = ev[np.argsort(rank[ev], kind="stable")][:n_eval]
    return dev, ev


def cohort_summary(meta: pd.DataFrame, dev: np.ndarray, ev: np.ndarray) -> dict:
    def s(ix):
        m = meta.iloc[ix]
        return {"n": int(len(ix)), "launch_idx_min": int(m.launch_idx.min()), "launch_idx_max": int(m.launch_idx.max()),
                "categories": m.cat_id.value_counts().to_dict(), "stores": int(m.store_id.nunique()),
                "items": int(m.item_id.nunique())}
    return {"dev": s(dev), "eval": s(ev)}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
