from functools import lru_cache

import numpy as np
import torch
from torch import nn

from mission.settings import CHECKPOINTS, H

D = 11


def encode(x, gap, follow, k, ok):
    # A bin has known outcome once the event is observed, or its right edge has been passed.
    hit = gap[..., None] <= H
    known = (follow[..., None] >= H) | (gap <= follow)[..., None]
    context = np.concatenate(
        [x, known, hit & known, ok[..., None], np.where(ok[..., None], k, 0.0)], axis=-1
    )
    return context.astype("float32")


class RepairPFN(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.ce = nn.Sequential(nn.Linear(D + 26, width), nn.SiLU(), nn.Linear(width, width))
        self.qe = nn.Sequential(nn.Linear(D, width), nn.SiLU(), nn.Linear(width, width))
        self.att = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        self.read = nn.Sequential(nn.Linear(3 * width, 64), nn.SiLU(), nn.Linear(64, 39))

    def forward(self, ctx, query, blank=False):
        c = self.ce(ctx)
        q = self.qe(query)
        a = self.att(q, c, c, need_weights=False)[0]
        pool = c.mean(1, keepdim=True).expand_as(a)
        raw = self.read(torch.cat([q, a * (not blank), pool * (not blank)], dim=-1))
        return raw[..., :5], raw[..., 5:].reshape(*q.shape[:-1], 2, 17)


@torch.no_grad()
def predict(model, c, q, blank=False):
    a, b = model(torch.as_tensor(c), torch.as_tensor(q), blank)
    p = a.softmax(-1).cumsum(-1)[..., :4]
    cond = b.softmax(-1)
    joint = cond * torch.stack([1 - p[..., 2], p[..., 2]], dim=-1).unsqueeze(-1)
    assert (p.diff() >= -1e-6).all() and torch.allclose(
        joint.sum((-2, -1)), torch.ones_like(p[..., 0]), atol=2e-6
    )
    return p.numpy(), joint.numpy()


@lru_cache(None)
def load(seed):
    model = RepairPFN()
    model.load_state_dict(
        torch.load(CHECKPOINTS / f"attention_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()
