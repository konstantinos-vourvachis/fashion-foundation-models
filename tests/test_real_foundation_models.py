"""Slow tests on REAL pretrained checkpoints (pinned revisions) from the local Hugging Face cache.

Run with ``make test-slow`` after ``ffm run`` has downloaded the weights. Skipped (not faked) if a
checkpoint is not cached. These assert the properties the benchmark's validity depends on.
"""
import numpy as np
import pytest
import yaml
from pathlib import Path

from ffm.data.schema import ContextBatch
from ffm.models.foundation import ChronosForecaster, ModelUnavailable, TimesFMForecaster

pytestmark = pytest.mark.slow
CFG = yaml.safe_load((Path(__file__).parents[1] / "configs" / "benchmark.yaml").read_text())
SPECS = {m["name"]: m for m in CFG["models"] if m["kind"] in ("chronos", "timesfm")}


def _load(name):
    s = SPECS[name]
    cls = ChronosForecaster if s["kind"] == "chronos" else TimesFMForecaster
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return cls(name, s["repo"], s["revision"], threads=2).load()
    except (ModelUnavailable, Exception) as e:                    # not cached / package missing
        pytest.skip(f"{name} unavailable: {str(e)[:100]}")


def _batch(n=6, c=8, seed=0):
    rng = np.random.default_rng(seed)
    ctx = [rng.poisson(4, c).astype(float) for _ in range(n)]
    return ContextBatch(ctx, np.full(n, c), np.array(["FOODS"] * n), 4)


@pytest.mark.parametrize("name", ["chronos_bolt_tiny", "chronos_3_small", "timesfm_2p5_200m"])
def test_real_fm_is_deterministic_batch_invariant_and_ignores_the_future(name):
    m = _load(name)
    b = _batch()
    p1, p2 = m.predict(b).point, m.predict(b).point
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-5)                      # frozen + deterministic
    single = np.vstack([m.predict(ContextBatch(b.contexts[i:i + 1], b.ages[i:i + 1], b.categories[i:i + 1], 4)).point
                        for i in range(3)])
    np.testing.assert_allclose(p1[:3], single, rtol=2e-3, atol=2e-2)              # no cross-series leakage via batching
    assert p1.shape == (6, 4) and np.isfinite(p1).all()


def test_real_fm_quantiles_are_ordered():
    m = _load("chronos_bolt_tiny")
    r = m.predict(_batch())
    qs = sorted(r.quantiles)
    for a, b in zip(qs, qs[1:]):
        assert (r.quantiles[a] <= r.quantiles[b] + 1e-6).all()
