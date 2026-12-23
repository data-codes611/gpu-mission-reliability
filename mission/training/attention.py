import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mission.inputs.features import features
from mission.models.attention import D, RepairPFN, encode
from mission.settings import CHECKPOINTS, H


def synthetic(rng, b=32, n=64, q=16):
    # Each task is a repair-landmark sample; histories are simulated within landmark, not linked between rows.
    # A shared frailty is held fixed for each node's recurrent sequence.
    shape = (b, n + q)
    u = lambda *dims: rng.random(dims or shape)
    z = lambda *dims: rng.standard_normal(dims or shape)
    strength = u(b, 1) * 1.6
    frail = z() * strength
    rates = -2.5 + z(b, 1) * 0.85
    weights = z(b, 6) * 0.85
    durbeta = 0.52 * z(b, 1)
    markov = u(b, 1) * 0.7
    mt = u(b, 1) * 1.3 - 0.4
    scale = np.exp(4.95 + z(b, 1) * 0.72)
    fast = np.exp(0.23 + z(b, 1) * 0.77)
    node_n = np.minimum(rng.geometric(0.22 + 0.6 * u(b, 1), size=shape) - 1, 6)
    prior_count = np.zeros(shape)
    prev = np.zeros(shape)
    prevkind = np.full(shape, -1)
    frail_load = u(b, 1) + 0.15
    shockprob = 0.005 + 0.095 * u(b, 1)
    bg = np.exp(-4.1 + 0.78 * z(b, 1))
    shockload = u(b, 1) * 0.60
    for j in range(7):
        ids = np.where(node_n >= j)
        # Process rows still active; do not use subsequent labels for selecting the query landmark.
        row = ids[0]
        count = len(row)
        new = np.searchsorted([0.48, 0.62, 0.74, 0.85, 0.94, 1.0], rng.random(count))
        same = (rng.random(count) < markov[row, 0]) & (j > 0)
        c = np.where(same, prevkind[ids], new)
        duration = np.exp(0.0 + 1.6 * rng.normal(size=count) + 0.25 * frail[ids])
        lin = (
            rates[row, 0]
            + weights[row, c]
            + frail[ids]
            + durbeta[row, 0] * np.log1p(duration)
            + mt[row, 0] * ((prev[ids] <= 7) & (j > 0))
        )
        instant = rng.random(count) < 1 / (1 + np.exp(-lin))
        mean = np.where(instant, fast[row, 0], scale[row, 0]) * np.exp(
            -frail_load[row, 0] * frail[ids] * 0.5
        )
        gap = rng.exponential(mean)
        shock = rng.random(count) < shockprob[row, 0]
        affected = shock & (rng.random(count) < shockload[row, 0])
        gap = np.where(affected, np.minimum(gap, 7 * rng.random(count)), gap)
        if j == 0:
            xt = np.zeros((*shape, D), dtype="float32")
            gt = np.zeros(shape)
            shockt = np.zeros(shape)
        final = node_n[ids] == j
        slot = (ids[0][final], ids[1][final])
        xt[slot] = features(
            c[final],
            duration[final],
            node_n[slot],
            prev[slot],
            prior_count[slot],
            (c[final] == prevkind[slot]),
        )
        gt[slot] = gap[final]
        shockt[slot] = shock[final]
        prev[ids] = gap
        prevkind[ids] = c
        prior_count[ids] += gap <= 7
    # Given the common shock, the 16 other active servers fail independently.
    prob = 1 - (1 - bg.clip(0.0001, 0.5)) * (1 - shockt * shockload)
    other = rng.binomial(16, prob)
    follow = u(b, n) * (30 + 290 * u(b, 1))
    ok = (follow >= 7) & (u(b, n) > 0.12)
    mass = np.eye(17)[other[:, :n]]
    ctx = encode(xt[:, :n], gt[:, :n], follow, mass, ok)
    target = np.searchsorted(H, gt[:, n:])
    return tuple(torch.as_tensor(v) for v in [ctx, xt[:, n:], target, other[:, n:].astype("int64")])


def fit(seed):
    steps = 2000
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = RepairPFN()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    t = time.time()
    report = []
    for step in range(1, steps + 1):
        c, q, y, k = synthetic(rng)
        a, b = model(c, q, blank=step % 10 == 0)
        row = b.gather(2, (y <= 2).long()[..., None, None].expand(-1, -1, 1, 17)).squeeze(2)
        loss1 = F.cross_entropy(a.flatten(0, 1), y.flatten())
        loss2 = F.cross_entropy(row.flatten(0, 1), k.flatten())
        opt.zero_grad(set_to_none=True)
        (loss1 + loss2).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        report.append([step, loss1.item(), loss2.item()])
        if step % 500 == 0 or step == steps:
            print(
                "attention",
                seed,
                step,
                np.mean(report[-100:], axis=0)[1:],
                round(time.time() - t, 1),
                "sec",
                flush=True,
            )
    assert np.isfinite(report).all()
    torch.save(model.state_dict(), CHECKPOINTS / f"attention_{seed}.pt")
