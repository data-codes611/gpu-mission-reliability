import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def scores(predictions):
    rows = []
    for h, f in predictions.groupby("h"):
        y = f.y.to_numpy()
        for key in (
            "structured",
            "fixed",
            "EB_detail",
            "RF",
            "GammaRE",
            "Rate",
            "PFN",
            "Ridge",
            "KM",
        ):
            a = f[key].clip(1e-6, 1 - 1e-6).to_numpy()
            ece = abs(np.bincount((a * 10).astype(int), weights=a - y)).sum() / len(a)
            rows.append(
                [
                    h,
                    key,
                    100 * a.mean(),
                    100 * a.std(ddof=1),
                    *np.percentile(100 * a, [10, 90]),
                    100 * a[y == 0].mean(),
                    100 * a[y == 1].mean(),
                    1000 * ((a - y) ** 2).mean(),
                    1000 * nll(y, a).mean(),
                    100 * ece,
                    100 * roc_auc_score(y, a),
                    100 * average_precision_score(y, a),
                ]
            )
    return pd.DataFrame(
        rows, columns="h model mean sd p10 p90 non_event event brier log_loss ece auc ap".split()
    )
