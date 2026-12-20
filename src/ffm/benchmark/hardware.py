"""Hardware / environment capture for reproducibility and latency disclosure."""
from __future__ import annotations

import os
import platform
import sys
from importlib import metadata


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_gb() -> float | None:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        return None


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.environ.get("container") is not None or os.path.exists("/run/.containerenv")


def hardware_info(threads: int | None = None) -> dict:
    info = {
        "cpu_model": _cpu_model(), "logical_cores": os.cpu_count(), "ram_gb": _mem_gb(),
        "gpu": "none (CPU-only; CUDA not used)", "os": platform.platform(), "python": sys.version.split()[0],
        "container": _in_container(), "threads_configured": threads,
        "execution_environment": "cloud container (shared vCPU, no GPU); wall-clock timings are indicative, not dedicated-hardware",
    }
    for pkg in ("torch", "numpy", "pandas", "scipy", "lightgbm", "statsforecast", "statsmodels",
                "chronos-forecasting", "timesfm", "transformers", "huggingface_hub", "mlflow", "scikit-learn"):
        try:
            info.setdefault("packages", {})[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return info
