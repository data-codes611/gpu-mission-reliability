import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from mission.evaluation.cohorts import weights


def followup(D, P, all_spells):
    h = np.arange(1, 121) / 4
    q = P[D.age.values[P.i] >= 30].copy()
    q["weight"] = weights(q)

    nxt = {}
    for t, x in P.groupby("t"):
        live = set(all_spells.node[all_spells.t <= t]) - set(
            all_spells.node[(all_spells.a <= t) & (all_spells.t > t)]
        )
        future = D[D.a > t].groupby("node").a.min() - t
        nxt[t] = dict.fromkeys(live, np.inf)
        nxt[t].update(future[future.index.isin(live)].to_dict())
    gaps = []
    counts = []
    for r in P.itertuples():
        z = nxt[r.t].copy()
        gaps.append([z.pop(r.node), z.pop(r.peer)])
        assert len(z) == r.N
        counts.append(np.searchsorted(sorted(z.values()), h, side="right"))
    y, z = np.array(gaps).T[:, :, None] <= h
    hits = np.array(counts)
    assert np.all(y[:, 27] == P.y) and np.all(z[:, 27] == P.z) and np.all(hits[:, 27] == P.F)
    assert np.all((D.gap.values[q.i, None] <= h) == y[q.index]) and np.all(
        (D.gap.values[q.j, None] <= q.u.values[:, None] + h) == z[q.index]
    )
    return q, h, y[q.index].astype(float), z[q.index].astype(float), hits[q.index]


def duration(D, P, all_spells):
    q, h, y, z, F = followup(D, P, all_spells)
    # Exact sequential drawing without replacement, retaining the probabilities for 0 through 2 failures.
    n = q.N.values[:, None]
    w = q.weight.values
    b = np.arange(3)
    prob = np.zeros((*F.shape, 3))
    prob[..., 0] = 1
    X = np.arange(2, 112)
    A, B, H = np.empty((3, len(X), len(h), 3))
    for k, m in enumerate(X - 1):
        p = np.clip((F[..., None] - b) / (n - m + 1)[..., None], 0, 1)
        nxt = prob * (1 - p)
        nxt[..., 1:] += prob[..., :-1] * p[..., :-1]
        prob = nxt
        H[k] = np.einsum("i,ijk->jk", w, prob)
        tail = 1 - H[k].cumsum(1)
        A[k] = tail + np.einsum("i,ij,ijk->jk", w, y, prob)
        B[k] = tail + np.einsum("i,ij,ijk->jk", w, z, prob)
        if m in [1, 16, 64, 110]:
            assert np.allclose(
                prob[:, [3, 27, 119]], hypergeom.pmf(b, n[..., None], F[:, [3, 27, 119], None], m)
            )
    for b in range(3):
        assert np.allclose([A[15, 27, b], B[15, 27, b]], [w @ q[f"keep{b}"], w @ q[f"swap{b}"]])
    for r in [A, B]:
        assert r.min() > -1e-10 and r.max() < 1 + 1e-10
        assert (np.diff(r, axis=1) >= -1e-10).all() and (np.diff(r, axis=0) >= -1e-10).all()

    size, days, b = np.meshgrid(X, h, np.arange(3), indexing="ij")
    return pd.DataFrame(
        dict(
            size=size.ravel(),
            days=days.ravel(),
            b=b.ravel(),
            readmit=A.ravel(),
            substitute=B.ravel(),
            pivotal=H.ravel(),
        )
    )


def peer_counts(P):
    size = np.arange(2, 112)
    rows = []
    for fold, d in P.groupby("fold"):
        w = weights(d)
        y = np.array(
            [
                w @ hypergeom.pmf(b, d.N.values[:, None], d.F.values[:, None], size - 1)
                for b in range(4)
            ]
        )
        assert np.allclose(y[:3, 15], w @ d[["h0", "h1", "h2"]])
        y = np.vstack([y, (1 - y.sum(0)).clip(min=0)])
        assert np.allclose(y.sum(0), 1)
        rows.append(
            pd.DataFrame(
                dict(
                    fold=fold,
                    anchors=d.i.nunique(),
                    size=size,
                    **dict(zip(["K0", "K1", "K2", "K3", "K4plus"], y)),
                )
            )
        )

    return pd.concat(rows, ignore_index=True)
