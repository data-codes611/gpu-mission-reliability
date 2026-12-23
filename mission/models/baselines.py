import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mission.inputs.features import X
from mission.settings import H


def km(d, cut):
    g = d.gap.to_numpy()
    a = cut - d.t.to_numpy()
    tt = np.minimum(g, a)
    hit = np.unique(g[(g <= a) & (g <= 30)])
    risk = (tt[:, None] >= hit).sum(0)
    death = ((g[:, None] == hit) & (g[:, None] <= a[:, None])).sum(0)
    return np.array([1 - np.prod(1 - death[hit <= h] / risk[hit <= h]) for h in H])


def exposure(t):
    return np.clip(t[:, None] - np.r_[0, H[:-1]], 0, np.diff(np.r_[0, H]))


def gamma_piecewise(history, q, cut):
    # Frailty u ~ Gamma(k,k). Censor exposure at 30 d, then empirical Bayes posterior update.
    a = cut - history.t.to_numpy()
    g = history.gap.to_numpy()
    obs = (g <= a) & (g <= 30)
    ev = np.bincount(np.searchsorted(H, g[obs]), minlength=4)
    ids, idx = np.unique(history.node, return_inverse=True)
    z = np.bincount(idx, weights=obs, minlength=len(ids))
    e = np.zeros((len(ids), 4))
    np.add.at(e, idx, exposure(np.minimum(g, a)))

    def obj(v):
        k = np.exp(v[-1])
        rate = np.exp(v[:-1])
        return -(
            ev @ v[:-1]
            + np.sum(gammaln(k + z) - gammaln(k) + k * v[-1] - (k + z) * np.log(k + e @ rate))
        )

    init = np.log(np.r_[(ev + 0.5) / (e.sum(0) + 5), 1.0])
    out = minimize(obj, init, method="L-BFGS-B", bounds=[(-11, 1)] * 4 + [(-4, 5)])
    if not out.success:
        out = minimize(obj, init, method="Powell", bounds=[(-11, 1)] * 4 + [(-4, 5)])
    assert out.success
    rate = np.exp(out.x[:-1])
    k = np.exp(out.x[-1])
    cum = np.cumsum(rate * np.diff(np.r_[0, H]))
    z = dict(zip(ids, z))
    dur = dict(zip(ids, e @ rate))
    return np.stack(
        [1 - ((k + dur.get(i, 0)) / (k + dur.get(i, 0) + cum)) ** (k + z.get(i, 0)) for i in q.node]
    )


def classical(d, q, cut):
    pred = {"KM": np.tile(km(d, cut), (len(q), 1)), "GammaRE": gamma_piecewise(d, q, cut)}
    for j, h in enumerate(H):
        tr = d[d.t + h <= cut]
        assert len(tr) and tr.t.max() <= q.t.min() - h + 1e-9
        x = X(tr)
        test = X(q)
        y = tr.gap.le(h).to_numpy(dtype=int)
        p = (y.sum() + 0.5) / (len(y) + 1)
        freq = np.full(len(q), p)
        out = {"Rate": freq}
        eq = q.detail.to_numpy()[:, None] == tr.detail.to_numpy()[None, :]
        out["EB_detail"] = (eq @ y + 10 * p) / (eq.sum(1) + 10)
        for name, model in [
            ("Ridge", make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))),
            (
                "RF",
                RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=8, random_state=71, n_jobs=1
                ),
            ),
        ]:
            out[name] = (
                model.fit(x, y).predict_proba(test)[:, 1] if len(np.unique(y)) == 2 else freq
            )
        for name, v in out.items():
            if name not in pred:
                pred[name] = np.empty((len(q), len(H)))
            pred[name][:, j] = v
    return pred
