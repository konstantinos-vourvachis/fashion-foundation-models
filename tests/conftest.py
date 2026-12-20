import numpy as np
import pytest

from ffm.data.schema import ContextBatch
from ffm.data.synthetic import make_synthetic_launches
from ffm.data.windows import build_eval_windows


@pytest.fixture(scope="session")
def synth():
    meta, mat = make_synthetic_launches(n=40, weeks=12, seed=1)
    return meta, mat


@pytest.fixture()
def windows8(synth):
    meta, mat = synth
    return build_eval_windows("C", meta.series_id, mat, meta.cat_id, origin=8, context_len=8, horizon=4)


def batch_of(ctxs, cats=None, age=None, horizon=4):
    ctxs = [np.asarray(c, float) for c in ctxs]
    return ContextBatch(ctxs, np.full(len(ctxs), len(ctxs[0]) if age is None else age), cats or ["tops"] * len(ctxs), horizon)
