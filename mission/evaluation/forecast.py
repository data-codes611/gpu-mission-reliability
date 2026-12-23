import numpy as np
import pandas as pd
import torch

from mission.inputs.events import hyper
from mission.inputs.features import X
from mission.models.attention import encode, load, predict
from mission.models.baselines import classical
from mission.models.hazard import get, statistics
from mission.settings import CUTS, SEEDS, H


def real_context(d, cut):
    assert d.t.le(cut).all()
    elapsed = cut - d.t.to_numpy()
    good = (elapsed >= 7) & d.N.ge(16).values & d.up.values
    mass = np.zeros((len(d), 17))
    if good.any():
        mass[good] = hyper(d[good])
    return encode(X(d), d.gap.to_numpy(), elapsed, mass, good)


def stats(tr, q, cut):
    z = pd.factorize(pd.concat([tr.kind + "|" + tr.detail, q.kind + "|" + q.detail]))[0]
    n = len(tr)
    return statistics(
        tr.cls.to_numpy()[None],
        z[None, :n],
        tr.gap.to_numpy()[None],
        cut - tr.t.to_numpy()[None],
        q.cls.to_numpy()[None],
        z[None, n:],
    )[0]


def score_counts(A, x, variant="full"):
    with torch.no_grad():
        pred = np.mean(
            [
                get(k)(
                    torch.tensor(A, dtype=torch.float32),
                    torch.tensor(x, dtype=torch.float32),
                    variant,
                ).numpy()
                for k in SEEDS
            ],
            axis=0,
        )
    return pred


def untrained(A):
    n, x = A[..., :4], A[..., 4:]
    a = (x[..., 0, :] + 0.5) / (n[..., 0, :] + 1.0)
    for j in [1, 2]:
        a = (x[..., j, :] + 10 * a) / (n[..., j, :] + 10)
    return 1 - (1 - a).cumprod(-1)


def forecasts(d):
    rows = []
    for cut in CUTS:
        tr = d[d.t < cut]
        q = d[(d.t >= cut) & (d.t < cut + 35)]
        c = real_context(tr, cut)[None]
        x = X(q)[None]
        pr = classical(tr, q, cut)
        pr["PFN"] = np.mean([predict(load(s), c, x)[0][0] for s in SEEDS], 0)
        counts = stats(tr, q, cut)[None]
        pr["shrinkage"] = untrained(counts)[0]
        pr["shrinkage"] = untrained(counts)[0]
        pr["structured"] = score_counts(counts, x[..., 6:])[0]
        pr["fixed"] = score_counts(counts, x[..., 6:], "fixed")[0]
        for j, h in enumerate(H):
            test = q[["i", "node", "t", "fold"]].copy()
            test["h"] = h
            test["y"] = q.gap.le(h).astype(int)
            for name, p in pr.items():
                test[name] = p[:, j]
            rows.append(test[q.age >= h])
    return pd.concat(rows, ignore_index=True)
