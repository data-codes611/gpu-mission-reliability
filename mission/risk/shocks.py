import numpy as np
import pandas as pd
from scipy.stats import binom


def shock(b, m, prob, r, a):
    return (1 - prob) * (-0.08) * binom.pmf(b, m, 0.005) + prob * (a - 0.14) * binom.pmf(b, m, r)


def peer_shocks():
    m, r = np.meshgrid(np.arange(4, 65), np.arange(1, 61) / 200)
    rows = []
    for b in (1, 2, 3):
        z = shock(b, m, 0.10, r, 0.60) * 10000
        rows.append(
            pd.DataFrame(dict(m=m.ravel(), shock_peer=r.ravel(), b=b, difference_bp=z.ravel()))
        )
    return pd.concat(rows, ignore_index=True)


def susceptibility():
    x, y = np.meshgrid(np.arange(0, 40.1, 0.5) / 100, np.arange(14, 81) / 100)
    marginal = (-0.08) * (1 - x) + x * (y - 0.14)
    rows = []
    for m in (4, 16, 64):
        for b in range(3):
            z = shock(b, m, x, 0.12, y) * 10000
            rows.append(
                pd.DataFrame(
                    dict(
                        size=m + 1,
                        b=b,
                        shock_probability=x.ravel(),
                        candidate_risk=y.ravel(),
                        margin_bp=marginal.ravel() * 10000,
                        mission_bp=z.ravel(),
                    )
                )
            )
    return pd.concat(rows, ignore_index=True)
