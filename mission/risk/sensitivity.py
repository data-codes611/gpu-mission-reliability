import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, diags, vstack

from mission.models.peers import pmf


def box(p, G):
    if np.isinf(G):
        return np.zeros_like(p), np.ones_like(p)
    return p / (p + G * (1 - p)), G * p / (1 - p + G * p)


def support(score, w, p, G, order=None):
    """Conditional maximizer with fixed w-weighted marginal p on each row."""
    if G == 1:
        return np.broadcast_to(p[:, None], score.shape)
    lo, hi = box(p, G)
    if order is None:
        order = np.argsort(-score, axis=1, kind="stable")
    wt = np.take_along_axis(w, order, axis=1)
    cutoff = ((p - lo) / (hi - lo))[:, None]
    frac = np.clip((cutoff - (wt.cumsum(1) - wt)) / wt, 0, 1)
    q = np.empty_like(score)
    np.put_along_axis(q, order, lo[:, None] + frac * (hi - lo)[:, None], axis=1)
    return q


def supdiff(score, w, pa, pb, G):
    order = np.argsort(-score, axis=1, kind="stable")
    return support(score, w, pa, G, order) - support(-score, w, pb, G, order[:, ::-1])


def reversal(h0, h1, w, a, b, G):
    # max min(D0,-D1) attained via the scalar dual. Sign +1 means first candidate worse under zero tolerance.
    s = np.sign(a - b)
    lower = np.zeros(len(a))
    upper = np.ones(len(a))
    for _ in range(32):
        lam = 0.5 * (lower + upper)
        score = s[:, None] * (lam[:, None] * (h0 + h1) - h1)
        diff = supdiff(score, w, a, b, G)
        deriv = (s[:, None] * w * (h0 + h1) * diff).sum(1)
        upper = np.where(deriv >= 0, lam, upper)
        lower = np.where(deriv < 0, lam, lower)
    return (score * w * diff).sum(1)


def monotoneLP(w, h, a, b, G):
    # h has one signed row per desired inequality, with sign(A-B) still to apply.
    n = len(w)
    step = diags([1.0, -1.0], [0, 1], shape=(n - 1, n))
    inc = block_diag((step, step, csr_matrix((0, 1))))
    lhs = -np.sign(a - b) * w[None, :] * h
    ub = vstack((inc, csr_matrix(np.c_[lhs, -lhs, np.ones(len(h))])))
    eq = [np.r_[w, np.zeros(n + 1)], np.r_[np.zeros(n), w, 0]]
    low, high = box(np.array([a, b]), G)
    z = linprog(
        np.r_[np.zeros(2 * n), -1],
        A_ub=ub,
        b_ub=np.zeros(ub.shape[0]),
        A_eq=eq,
        b_eq=[a, b],
        bounds=[(low[0], high[0])] * n + [(low[1], high[1])] * n + [(None, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    assert z.success, z.message
    v = z.x[:-1].reshape(2, n)
    assert np.min(np.diff(v, axis=1)) >= -1.0e-8 and np.max(np.abs(v @ w - [a, b])) < 1e-8
    assert abs((np.sign(a - b) * h @ (w * (v[0] - v[1]))).min() - z.x[-1]) < 1.0e-8
    return z.x[-1]


def margins(f, hist, w, agg):
    sizes = (4, 8, 16, 32, 64)
    W = w @ agg
    pm = np.vstack([pmf(hist, m)[:, :2].T * [[1], [-1]] for m in sizes])
    H = (pm[None, :, :] * w[:, None, :]) @ agg / W[:, None, :]
    a = f.structuredA.values
    b = f.structuredB.values
    assert (W > 0).all() and np.allclose((W[:, None, :] * H).sum(-1), w @ pm.T)
    for G in [1.5, 2.0, 4.0, 8.0, np.inf]:
        u = f[["i", "j", "fold"]].copy()
        u["gamma"] = G
        h0 = np.broadcast_to(pm[4], w.shape)
        h1 = np.broadcast_to(-pm[5], w.shape)
        u["m16"] = reversal(h0, h1, w, a, b, G)
        for name, sl in [("mono", slice(4, 6)), ("mono_all", slice(None))]:
            u[name] = [monotoneLP(v, j[sl], x, y, G) for v, j, x, y in zip(W, H, a, b)]
        assert np.all(u.mono <= u.m16 + 1e-7) and np.all(u.mono_all <= u.mono + 1e-7)
        yield u
