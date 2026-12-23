import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def delay(D, Q, A):
    d = np.arange(97) / 96
    t = Q.t.values[:, None] + d
    N = np.zeros_like(t)
    F = np.zeros_like(t)
    live = (Q.age.values[:, None] >= 7 + d) & (Q.gap.values[:, None] > d)
    for who, z in A.groupby("node"):
        begins = z.a.sort_values().values
        end = z.t.sort_values().values
        n = np.searchsorted(begins, t, side="right")
        up = (n == np.searchsorted(end, t, side="right")) & (n > 0)
        own = Q.node.values == who
        live[own] &= n[own] == n[own, :1]
        up[own] = False
        N += up
        h = D.a[D.node == who].sort_values().values
        F += up & (np.searchsorted(h, t + 7, side="right") > np.searchsorted(h, t, side="right"))
    y = Q.gap.values[:, None] <= 7 + d
    assert np.all(np.diff(live.sum(0)) <= 0) and live[:, -1].sum() == 155

    rows = []
    for b in (0, 1):
        v = 100 * hypergeom.pmf(b, N, F, 16) * (y - (F - b) / (N - 16))
        eligible = (v * live).sum(0) / live.sum(0)
        fixed = v[live[:, -1]].mean(0)
        initial = (v[:, :1] * live).sum(0) / live.sum(0)

        rows.append(
            pd.DataFrame(
                dict(
                    b=b,
                    hours=24 * d,
                    n=live.sum(0),
                    eligible_pp=eligible,
                    fixed_pp=fixed,
                    zero_time_current_sample_pp=initial,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)
