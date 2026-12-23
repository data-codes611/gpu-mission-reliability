import time

import numpy as np
import torch
from scipy.special import expit

from mission.models.hazard import HazardPFN, statistics
from mission.settings import CHECKPOINTS, H


def draw(rng, b=24, n=128, q=12):
    # Per-world marked piecewise hazards; latent node frailty recurs within history.
    shape = (b, n + q)
    z = rng.standard_normal
    base = np.array([-2.65, -3.30, -3.18, -2.05]) + z((b, 1, 4)) * 0.75 + z((b, 1, 1)) * 0.8
    c = np.searchsorted([0.44, 0.60, 0.72, 0.84, 0.93, 1], rng.random(shape))
    subtype = np.searchsorted([0.6, 0.77, 0.87, 0.95, 1], rng.random(shape))
    d = c * 5 + subtype
    row = np.arange(b)[:, None]
    rate = (
        base
        + z((b, 6, 1))[row, c] * rng.uniform(0, 1.1, (b, 1, 1))
        + z((b, 30, 1))[row, d] * rng.uniform(0, 1.35, (b, 1, 1))
    )
    frail = z(shape) * rng.uniform(0, 0.95, (b, 1))
    repeats = np.minimum(rng.geometric(0.24 + 0.55 * rng.random((b, 1)), size=shape) - 1, 8)
    duration = rng.lognormal(0, 1.6, shape)
    gap0 = rate + frail[..., None]
    prevp = 1 - (1 - expit(gap0[..., :3])).prod(-1)
    recent = rng.binomial(repeats, prevp)
    prev = np.where(
        repeats > 0,
        np.where(
            (recent > 0) & (rng.random(shape) < recent / np.maximum(repeats, 1)),
            rng.uniform(0.01, 7, shape),
            7 + rng.exponential(85, shape),
        ),
        0,
    )
    same = (repeats > 0) & (rng.random(shape) < 0.45)
    x = np.stack(
        [
            np.log1p(np.minimum(duration, 60)) / 2,
            np.log1p(repeats),
            np.log1p(prev) / 4,
            np.log1p(recent),
            same,
        ],
        axis=-1,
    ).astype("float32")
    adjust = x @ (0.23 * z((b, 5, 1)))
    hit = rng.random(gap0.shape) < expit(gap0 + adjust)
    gap = np.where(hit, H, 1000).min(-1)
    follow = rng.uniform(0, 1, (b, n)) * rng.uniform(35, 340, (b, 1))
    follow[np.arange(n)[None, :] >= rng.integers(25, n + 1, (b, 1))] = -1
    agg = statistics(c[:, :n], d[:, :n], gap[:, :n], follow, c[:, n:], d[:, n:])
    return (
        torch.tensor(agg),
        torch.tensor(x[:, n:]),
        torch.tensor(np.searchsorted(H, gap[:, n:]), dtype=torch.long),
    )


def fit(seed):
    rng = np.random.default_rng(seed + 5800)
    torch.manual_seed(seed)
    model = HazardPFN()
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500, eta_min=0.0002)
    trace = []
    t = time.time()
    for i in range(1500):
        ctx, x, y = draw(rng)
        p = model(ctx, x)
        mass = torch.diff(
            p, dim=-1, prepend=torch.zeros_like(p[..., :1]), append=torch.ones_like(p[..., :1])
        )
        loss = -(mass.gather(2, y[..., None]).clamp_min(1e-7)).log().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        trace.append(loss.item())
    assert np.isfinite(trace).all()
    print("hazard", seed, np.mean(trace[-100:]), round(time.time() - t, 1), flush=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"hazard_{seed}.pt")
