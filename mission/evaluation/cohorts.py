import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def weights(g):
    w = 1 / g.groupby("i").i.transform("size") / g.i.nunique()
    assert np.isclose(w.sum(), 1)
    return w


def by_fold(g):
    yield from g.groupby("fold")
    yield "All", g


def thin(q):
    keep = []
    for _, g in q.drop_duplicates("i").sort_values("t").groupby("node"):
        last = -np.inf
        for r in g.itertuples():
            if r.t >= last + 7:
                keep.append(r.i)
                last = r.t
    return q[q.i.isin(keep)]


def cohorts(p):
    same = p[p.same]
    return dict(
        recent7=p,
        same=same,
        detail=p[p.exact],
        same_count=p[p.same & p.count_match],
        same_nonoverlap=thin(same),
    )


def availability(T, sets):
    rows = []
    for k, f in sets.items():
        for fold, g in by_fold(f):
            n = g.i.nunique()
            total = len(T) if fold == "All" else T.fold.eq(fold).sum()
            assert g.i.isin(T.i).all() and n <= total
            rows.append(
                [
                    k,
                    fold,
                    total,
                    n,
                    100 * n / total,
                    len(g),
                    len(g) / n,
                    g.node.nunique(),
                    g.peer.nunique(),
                    len(np.union1d(g.node, g.peer)),
                    *(g.u * 24).quantile([0.25, 0.50, 0.75]).values,
                ]
            )
    return pd.DataFrame(
        rows,
        columns="cohort fold tested matched percent pairs per_return returns substitutes nodes p25 median p75".split(),
    )


def contributions(sets):
    rows = []
    for k in ["recent7", "same"]:
        g = sets[k]
        w = weights(g)
        A = (g.y > g.z).astype(float)
        B = (g.z > g.y).astype(float)

        for size in (5, 9, 17, 33, 65):
            assert (g.N >= size - 1).all()
            for b in range(3):
                h = hypergeom.pmf(b, g.N, g.F, size - 1)
                a = w @ (h * A)
                d = w @ (h * B)
                if size == 17:
                    assert np.isclose(a - d, g.groupby("i")["true" + str(b)].mean().mean())
                    np.testing.assert_allclose(h, g["h" + str(b)])
                assert a > 0 and d > 0
                gross = a + d
                parts = ((A + B) * h).groupby(g.i).mean().sort_values(ascending=False)
                cumulative = parts.cumsum() / parts.sum()
                assert np.isclose(parts.mean(), gross)
                rows.append(
                    [
                        k,
                        size,
                        b,
                        w @ h * 100,
                        100 * a / (w @ A),
                        100 * d / (w @ B),
                        a * 1e4,
                        d * 1e4,
                        gross * 1e4,
                        100 * (1 - abs(a - d) / gross),
                        parts.sum() ** 2 / (parts**2).sum(),
                        100 * cumulative.iloc[int(np.ceil(len(cumulative) * 0.10)) - 1],
                        np.searchsorted(cumulative, 0.50) + 1,
                    ]
                )

    return pd.DataFrame(
        rows,
        columns="cohort size tolerance pivotal pivotal_a pivotal_b a_bp b_bp total_bp offset effective top_decile half".split(),
    )
