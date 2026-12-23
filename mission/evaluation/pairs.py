import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from mission.evaluation.forecast import real_context, score_counts, stats, untrained
from mission.inputs.events import ALL
from mission.inputs.features import X
from mission.models.attention import load, predict
from mission.models.peers import background
from mission.settings import SEEDS, H


def events(D, Q):
    a = []
    for r in Q.itertuples():
        t = r.t
        live = set(ALL.node[ALL.t <= t]) - set(ALL.node[(ALL.a <= t) & (ALL.t > t)]) - {r.node}
        failed = live.intersection(D.node[(D.a > t) & (D.a <= t + 7)])
        assert len(live) == r.N and len(failed) == r.F7
        alt = D[(D.t <= t) & (D.t >= t - 7) & D.node.isin(live)].groupby("node").tail(1)
        for j in alt.itertuples():
            assert j.node != r.node
            y = int(r.gap <= 7)
            z = int(j.node in failed)
            assert z == int(j.gap <= 7 + (t - j.t))
            a.append(
                [
                    r.i,
                    j.i,
                    r.node,
                    j.node,
                    t,
                    r.fold,
                    t - j.t,
                    r.kind == j.kind,
                    (r.kind, r.detail) == (j.kind, j.detail),
                    r.nprev == j.nprev,
                    y,
                    z,
                    r.N - 1,
                    r.F7 - z,
                ]
            )
    q = pd.DataFrame(a, columns="i j node peer t fold u same exact count_match y z N F".split())
    for b in [0, 1, 2]:
        h = hypergeom.pmf(b, q.N, q.F, 16)
        tail = hypergeom.sf(b, q.N, q.F, 16)
        q[f"h{b}"] = h
        q[f"keep{b}"] = tail + q.y * h
        q[f"swap{b}"] = tail + q.z * h
        q[f"true{b}"] = (q.y - q.z) * h
        assert np.allclose(q[f"keep{b}"] - q[f"swap{b}"], q[f"true{b}"])
    assert np.all(q.true0 * q.true1 >= 0)
    assert (len(q), q.same.sum(), q.loc[q.same, "i"].nunique()) == (1232, 549, 144)
    return q


def curves(D, tr, q, cut):
    # Remove both nodes from the context. Queries retain their own observable history.
    A = D.loc[q.i].reset_index(drop=True)
    B = D.loc[q.j].reset_index(drop=True)
    x = pd.concat([A, B], ignore_index=True)
    full = stats(tr, x, cut)
    drop = {who: stats(part, x, cut) for who, part in tr.groupby("node")}
    grouped = np.stack(np.split(full, 2), axis=1)
    for l, (n, m) in enumerate(zip(q.node, q.peer)):
        for s in (n, m):
            if s in drop:
                grouped[l] -= drop[s][[l, l + len(q)]]
    assert (grouped >= 0).all()
    f = np.stack(np.split(X(x)[:, 6:], 2), axis=1)
    out = {
        "structured": score_counts(grouped, f),
        "fixed": untrained(grouped),
        "coarse": score_counts(grouped, f, "coarse"),
    }
    n = grouped[..., :4].sum(2)
    hits = grouped[..., 4:].sum(2)
    out["age"] = 1 - np.cumprod(1 - (hits + 0.5) / (n + 1), axis=2)
    # Variable-size contexts batched by the excluded row count; no zero-padding.
    ctx = real_context(tr, cut)
    keep = (tr.node.values[None, :] != q.node.values[:, None]) & (
        tr.node.values[None, :] != q.peer.values[:, None]
    )
    out["initial"] = np.zeros((len(q), 2, 4))
    feats = np.stack(np.split(X(x), 2), axis=1)
    for count in np.unique(keep.sum(1)):
        ii = np.where(keep.sum(1) == count)[0]
        for pos in range(0, len(ii), 96):
            ix = ii[pos : pos + 96]
            cs = np.stack([ctx[keep[i]] for i in ix])
            out["initial"][ix] = np.mean(
                [predict(load(s), cs, feats[ix])[0] for s in SEEDS], axis=0
            )
    for v in out.values():
        assert np.isfinite(v).all() and (v >= 0).all() and (v < 1).all()
    return out


def conditional(p, t, h=7):
    a = np.c_[np.zeros(len(t)), p]

    def interp(u):
        assert np.all((u >= 0) & (u <= 30))
        grid = np.r_[0, H]
        j = np.searchsorted(grid, u, side="right").clip(1, len(grid) - 1)
        w = (u - grid[j - 1]) / (grid[j] - grid[j - 1])
        x = np.log1p(-a)
        y = (1 - w) * x[np.arange(len(j)), j - 1] + w * x[np.arange(len(j)), j]
        return np.exp(y)

    prob = 1 - interp(t + h) / interp(t)
    assert np.all((prob >= 0) & (prob < 1))
    return prob


def pairs(D, Q):
    matched = events(D, Q)
    records = []
    for cut, g in matched.groupby("fold"):
        q = g.copy()
        tr = D[D.t < cut]
        for key, v in curves(D, tr, q, cut).items():
            for j, side in enumerate(("A", "B")):
                u = np.zeros(len(q)) if j == 0 else q.u.values
                q[key + side] = conditional(v[:, j], u)
                if key == "structured":
                    q["ignore_age" + side] = v[:, j, 2]
        ws, pm, _ = background(tr, q.t.values, cut)
        q["joint_h0"] = ws["learned"] @ pm[:, 0]
        q["joint_h1"] = ws["learned"] @ pm[:, 1]
        records.append(q)
    return pd.concat(records, ignore_index=True)
