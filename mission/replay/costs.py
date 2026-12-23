import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from mission.evaluation.cohorts import weights
from mission.models.peers import background

MODELS = ["age", "initial", "coarse", "fixed", "structured", "ignore_age"]


def swap_rule(P, model, pivot, cost):
    score = pivot * (P[model + "A"] - P[model + "B"]).values
    a = score[:, None] - cost
    return np.where(np.abs(a) < 1e-10, 0.5, (a > 0).astype(float))


def excess_loss(D, P):
    size = np.arange(5, 66)
    m = size - 1
    piv = np.empty((len(P), len(m)))
    for cut, x in P.groupby("fold"):
        tr = D[D.t < cut]
        h = tr[(tr.N >= 65) & (tr.t + 7 <= cut) & tr.up]
        w = background(tr, x.t.values, cut)[0]["learned"]
        hg = hypergeom.pmf(0, h.N.values[:, None], h.F7.values[:, None], m)
        piv[x.index] = w @ np.vstack([hg, (1 - 0.005) ** m, (1 - 0.12) ** m])
    real = (
        hypergeom.pmf(0, P.N.values[:, None], P.F.values[:, None], m) * (P.y - P.z).values[:, None]
    )
    np.testing.assert_allclose(piv[:, 12], P.joint_h0)
    np.testing.assert_allclose(real[:, 12], P.true0)
    w = weights(P).values
    rows = []
    for k, n in enumerate(size):
        if n in (9, 17, 33, 65):
            models = MODELS[:5]
            cost = np.arange(401) / 2000
        else:
            models = ["age", "fixed", "structured"]
            cost = np.arange(161) / 1000
        for name in models:
            take = swap_rule(P, name, piv[:, k], cost)
            extra = w @ (take * (cost - real[:, k, None])) - np.minimum(0, cost - w @ real[:, k])
            rows.append(pd.DataFrame(dict(size=n, model=name, cost=cost, excess=extra)))
    return pd.concat(rows, ignore_index=True)


def choices(P):
    cost = np.arange(21) / 100
    order = P.sort_values(["t", "i"]).drop_duplicates("i").set_index("i")
    rows = []
    for name in MODELS:
        take = swap_rule(P, name, P.joint_h0.values, cost)
        frac = pd.DataFrame(take, index=P.i).groupby(level=0).mean().loc[order.index].to_numpy()
        assert (np.diff(frac, axis=1) <= 0).all()
        rows.append(
            pd.DataFrame(
                dict(
                    model=name,
                    i=np.repeat(order.index, len(cost)),
                    fold=np.repeat(order.fold.values, len(cost)),
                    cost=np.tile(cost, len(order)),
                    swap=frac.ravel(),
                )
            )
        )
    return pd.concat(rows, ignore_index=True)
