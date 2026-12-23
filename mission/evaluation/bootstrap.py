import numpy as np
import pandas as pd


def bootstrap(T):
    # Bootstrap full calendar trajectories. Preserve all records belonging to the same node.
    T0 = T.sort_values(["t", "i"]).reset_index(drop=True)
    groups, index = np.unique(T0.node, return_inverse=True)
    L = len(groups)
    rep = np.random.default_rng(42119).multinomial(L, np.ones(L) / L, size=6000)[:, index]
    t, ix = np.unique(T0.t, return_index=True)
    end = np.r_[ix[1:], len(T0)] - 1

    rows = []
    for k in ("structured", "shrinkage"):
        x = ((T0[k] - T0.y) ** 2 - (T0.EB_detail - T0.y) ** 2).values
        y = x.cumsum()[end] * 1000 / len(x)
        data = ((rep * x).cumsum(1)[:, end] / rep.sum(1)[:, None]) * 1000
        assert np.isclose(y[-1], x.mean() * 1000)
        perc = np.quantile(data, [0.025, 0.10, 0.25, 0.75, 0.90, 0.975], axis=0)

        rows.append(
            pd.DataFrame(
                dict(
                    model=k,
                    day=t,
                    difference_per_1000=y,
                    **dict(zip(["lo95", "lo80", "lo50", "hi50", "hi80", "hi95"], perc))
                )
            )
        )
    return pd.concat(rows, ignore_index=True)
