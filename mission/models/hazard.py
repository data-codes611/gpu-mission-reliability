from functools import lru_cache

import numpy as np
import torch
from torch import nn

from mission.settings import CHECKPOINTS, H


def statistics(c, d, g, follow, qc, qd):
    # Four disjoint bins condition on survival at the left edge. Exclude all not-yet-mature bins symmetrically.
    comparable = (follow[..., None] >= H) & (g[..., None] > np.r_[0, H[:-1]])
    hit = comparable & (g[..., None] <= H)
    sig = np.concatenate([comparable, hit], axis=2).astype("float32")
    same = qc[:, :, None] == c[:, None, :]
    exact = qd[:, :, None] == d[:, None, :]
    assert not (exact & ~same).any()
    return np.stack([m.astype("float32") @ sig for m in [~same, same & ~exact, exact]], axis=2)


class HazardPFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 3))
        self.hist = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 4))
        self.mu = nn.Parameter(torch.tensor([-2.6, -3.3, -3.2, -2.0]))

    def forward(self, count, x, variant="full"):
        n, h = count.split(4, dim=-1)
        if variant == "coarse":
            n = n.clone()
            h = h.clone()
            n[..., 1, :] += n[..., 2, :]
            h[..., 1, :] += h[..., 2, :]
            n[..., 2, :] = 0
            h[..., 2, :] = 0
        assert (n >= h).all()
        observed = torch.cat([n.log1p(), (h + 0.5) / (n + 1)], dim=2).transpose(-1, -2)
        flags = torch.eye(4).expand(*observed.shape[:2], -1, -1)
        w = (
            1
            + torch.nn.functional.softplus(self.weights(torch.cat([observed, flags], -1)) + 2.1) * 6
        )
        if variant == "fixed":
            w = torch.full_like(w, 10.0)
        p = self.mu.sigmoid()
        for j in range(3):
            p = (w[..., j] * p + h[..., j, :]) / (w[..., j] + n[..., j, :])
        if variant != "fixed":
            p = torch.sigmoid(torch.logit(p, eps=1e-6) + self.hist(x).tanh())
        return 1 - (1 - p).cumprod(-1)


@lru_cache(None)
def get(seed):
    model = HazardPFN()
    model.load_state_dict(
        torch.load(CHECKPOINTS / f"hazard_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()
