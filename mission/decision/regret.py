import numpy as np
import pandas as pd

from mission.evaluation.cohorts import thin, weights


def integrated_regret(lo, hi):
    width = hi - lo
    u = np.clip(-lo, 0, width)
    v = np.clip(0.30 - lo, 0, width)

    def primitive(x):
        det = np.where(2 * x <= width, x**2 / 2, width**2 / 4 - (width - x) ** 2 / 2)
        mix = x**2 / 2 - np.divide(x**3, 3 * width, out=np.zeros_like(x), where=width > 0)
        return np.array([det, mix])

    ans = (primitive(v) - primitive(u)) / 0.30
    # Independent two-point Gauss quadrature split at the deterministic policy switch.
    check = np.zeros_like(ans)
    mid = np.clip(width / 2, u, v)
    for a, d in [(u, mid), (mid, v)]:
        for s in [-1, 1]:
            t = (a + d) / 2 + s * (d - a) / (2 * np.sqrt(3))
            check += np.array(
                [
                    np.minimum(t, width - t),
                    np.divide(t * (width - t), width, out=np.zeros_like(t), where=width > 0),
                ]
            ) * ((d - a) / 0.60)
    np.testing.assert_allclose(check, ans, atol=1e-12, rtol=0)
    assert np.min(ans) > -1e-12 and (ans[0] >= ans[1] - 1e-12).all()
    return ans


def reduction(a, d):
    assert a >= d > 0
    return [1e4 * a, 1e4 * d, 1e4 * (a - d), 100 * (1 - d / a)]


def regret(cp, D, p):
    f = cp.copy()
    f["int_d"], f["int_m"] = integrated_regret(f.low.to_numpy(), f.high.to_numpy())
    f["det_r"] = np.minimum((f.high - f.c).clip(lower=0), (f.c - f.low).clip(lower=0))
    f["mix_r"] = f["mix"] * (f.c - f.low).clip(lower=0)
    np.testing.assert_allclose(f.mix_r, (1 - f["mix"]) * (f.high - f.c).clip(lower=0), atol=2e-10)
    assert len(f) == 549 * 16 and not f.duplicated(["i", "j", "gamma", "b", "set"]).any()
    rows = []
    for tag, I in [
        ("same", p.i),
        ("disjoint", thin(p).i),
        ("unique", D.i[~D.t.duplicated(keep=False)]),
    ]:
        part = f[f.i.isin(I)]
        for (G, b, c), z in part.groupby(["gamma", "b", "c"]):
            for label, num in [("one", 1), ("two", 2), ("three", 3), ("six", 6)]:
                g = z[z.set == label]
                det, mix, dint, mint = weights(g) @ g[["det_r", "mix_r", "int_d", "int_m"]]
                rows.append([tag, G, b, c * 100, num, *reduction(det, mix), *reduction(dint, mint)])
    return pd.DataFrame(
        rows,
        columns="cohort gamma tolerance cost_percent count pure mix gain percent uniform_pure uniform_mix uniform_gain uniform_percent".split(),
    )
