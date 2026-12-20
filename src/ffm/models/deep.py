"""Pooled PyTorch models trained on development-cohort windows only: LSTM and N-BEATS."""
from __future__ import annotations

import numpy as np

from ..data.schema import ContextBatch, TrainWindows
from .base import Forecaster, ForecastResult
from .ml import CAT_CODES, _scale

N_CAT = 4


def _prep(ctxs, ages, cats):
    s = 1.0 + ctxs.mean(axis=1)
    z = ctxs / s[:, None]
    cat = np.zeros((len(ctxs), N_CAT), dtype=np.float32)
    for i, c in enumerate(cats):
        k = CAT_CODES.get(c, -1)
        if k >= 0:
            cat[i, k] = 1.0
    side = np.hstack([np.log1p(np.asarray(ages, float))[:, None] / 4.0, cat, (np.log(s) / 3.0)[:, None]]).astype(np.float32)
    return z.astype(np.float32), side, s


def _train_loop(net, tensors, epochs, lr, batch_size, seed, loss="l1"):
    import torch
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(tensors[0])
    lf = torch.nn.L1Loss() if loss == "l1" else torch.nn.MSELoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = [t[idx] for t in tensors[:-1]]
            opt.zero_grad()
            l = lf(net(*xb), tensors[-1][idx])
            l.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


class _TorchForecaster(Forecaster):
    family, needs_fit, min_history = "deep", True, 1

    def __init__(self, context_len: int, horizon: int = 4, epochs: int = 40, lr: float = 3e-3,
                 batch_size: int = 256, seed: int = 42, threads: int = 4):
        self.context_len, self.horizon = context_len, horizon
        self.min_history = context_len
        self.epochs, self.lr, self.batch_size, self.seed, self.threads = epochs, lr, batch_size, seed, threads
        self.net = None

    def applicable(self, context_len, horizon):
        if context_len != self.context_len:
            return False, f"model trained for context={self.context_len}"
        return True, ""

    def _build(self):
        raise NotImplementedError

    def _forward(self, z, side):
        raise NotImplementedError

    def fit(self, tr: TrainWindows):
        import torch
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        z, side, s = _prep(tr.contexts, tr.ages, tr.categories)
        y = (tr.targets / s[:, None]).astype(np.float32)
        self.net = self._build()
        _train_loop(self.net, [torch.from_numpy(z), torch.from_numpy(side), torch.from_numpy(y)],
                    self.epochs, self.lr, self.batch_size, self.seed)
        return self

    def predict(self, batch: ContextBatch):
        import torch
        torch.set_num_threads(self.threads)
        ctx = np.vstack([np.asarray(c, float) for c in batch.contexts])
        z, side, s = _prep(ctx, batch.ages, batch.categories)
        with torch.no_grad():
            p = self.net(torch.from_numpy(z), torch.from_numpy(side)).numpy() * s[:, None]
        return ForecastResult(p.astype(float))

    def get_config(self):
        return {"name": self.name, "context_len": self.context_len, "epochs": self.epochs, "lr": self.lr,
                "batch_size": self.batch_size, "seed": self.seed}

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        import torch
        self.net = self._build()
        self.net.load_state_dict(torch.load(path, weights_only=True))
        self.net.eval()
        return self


class LSTMPooled(_TorchForecaster):
    name, requires_age = "lstm_pooled", True

    def _build(self):
        import torch.nn as nn
        h, H, side_dim = 32, self.horizon, 1 + N_CAT + 1

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(2, h, batch_first=True)
                s.head = nn.Sequential(nn.Linear(h + side_dim, 64), nn.ReLU(), nn.Linear(64, H))

            def forward(s, z, side):
                import torch
                x = torch.stack([z, (z == 0).float()], dim=-1)
                _, (hn, _) = s.lstm(x)
                return nn.functional.softplus(s.head(torch.cat([hn[-1], side], dim=1)))
        return Net()


class NBeatsPooled(_TorchForecaster):
    """Generic N-BEATS (Oreshkin et al., 2020): stacked residual FC blocks with backcast/forecast.
    Pure univariate - it does not receive age or category."""
    name, requires_age = "nbeats", False

    def _build(self):
        import torch.nn as nn
        c, H, width, blocks = self.context_len, self.horizon, 128, 4

        class Block(nn.Module):
            def __init__(s):
                super().__init__()
                s.fc = nn.Sequential(nn.Linear(c, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
                s.back, s.fore = nn.Linear(width, c), nn.Linear(width, H)

            def forward(s, x):
                h = s.fc(x)
                return s.back(h), s.fore(h)

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.blocks = nn.ModuleList([Block() for _ in range(blocks)])

            def forward(s, z, side=None):
                res, out = z, 0
                for b in s.blocks:
                    bk, fc = b(res)
                    res = res - bk
                    out = out + fc
                return nn.functional.softplus(out)
        return Net()
