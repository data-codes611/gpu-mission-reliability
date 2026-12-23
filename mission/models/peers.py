from functools import lru_cache

import numpy as np
import torch
from scipy.stats import binom, hypergeom
from torch import nn

from mission.settings import CHECKPOINTS, SEEDS


class MixingLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 18), nn.SiLU(), nn.Linear(18, 1))

    def forward(self, age, y, rates):
        # rates, y, age shape [batch,n]; last two are pseudo-populations.
        t = (age / 28).log1p()
        out = []
        for status in [0.0, 1.0]:
            match = 1 - (y - status).abs()
            f = torch.stack(
                [t, match, y, torch.full_like(y, status), (rates * 50).log1p(), (age < 0).float()],
                -1,
            )
            score = self.net(f).squeeze(-1)
            score = score.masked_fill(age > 999, -1e6)
            out.append(score.softmax(-1))
        return torch.stack(out, 1)


def pmf(tr, m):
    N = tr.N.to_numpy()
    F = tr.F7.to_numpy()
    k = np.arange(m + 1)
    return np.r_[
        hypergeom.pmf(k, N[:, None], F[:, None], m),
        binom.pmf(k, np.full((2, 1), m), np.array([[0.005], [0.12]])),
    ]


@lru_cache(None)
def nets():
    out = []
    for s in SEEDS:
        m = MixingLaw()
        m.load_state_dict(
            torch.load(CHECKPOINTS / f"peers_{s}.pt", map_location="cpu", weights_only=True)
        )
        out.append(m.eval())
    return out


@torch.no_grad()
def background(tr, t, cut, m=16):
    h = tr[(tr.N >= 65) & (tr.t + 7 <= cut) & tr.up]
    N = len(t)
    r = torch.tensor(np.r_[(h.F7 / h.N).values, 0.005, 0.12], dtype=torch.float32)[None, :].expand(
        N, -1
    )
    y = torch.tensor(np.r_[h.gap.le(7).values.astype(float), 0.5, 0.5], dtype=torch.float32)[
        None, :
    ].expand(N, -1)
    age = torch.tensor(
        np.c_[t[:, None] - h.t.values[None, :], np.full((N, 2), -0.5)], dtype=torch.float32
    )
    ww = torch.stack([M(age, y, r) for M in nets()]).mean(0).numpy().astype(float)
    ww = ww / ww.sum(-1, keepdims=True)
    p = (h.gap.le(7).sum() + 0.5) / (len(h) + 1)
    w = (1 - p) * ww[:, 0] + p * ww[:, 1]
    weights = dict(learned=w, equal=np.tile(np.r_[np.full(len(h), 1 / len(h)), 0.0, 0.0], (N, 1)))
    assert (w > 0).all() and np.allclose(w.sum(1), 1)
    return weights, pmf(h, m), ww
