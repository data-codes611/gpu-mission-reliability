import numpy as np
from scipy.spatial import ConvexHull

from mission.risk.sensitivity import box


def hull(v):
    a = v - v[0]
    r = np.linalg.norm(a, axis=1)
    if max(r) < 1e-12:
        return v[:1]
    d = a[r.argmax()] / r.max()
    if np.max(abs(a @ np.array([-d[1], d[0]]))) < 1e-12:
        return v[[np.argmin(a @ d), np.argmax(a @ d)]]
    return v[ConvexHull(a).vertices]


def candidate(p, G, tail):
    lo, hi = box(p, G)
    if lo == hi:
        return (lo * tail[0, 1:])[None, :]
    alpha = (p - lo) / (hi - lo)
    L = tail[tail[:, 0] > alpha]
    R = tail[tail[:, 0] <= alpha]
    theta = (alpha - R[None, :, 0]) / (L[:, 0, None] - R[None, :, 0])
    x = R[None, :, 1:] + theta[..., None] * (L[:, None, 1:] - R[None, :, 1:])
    return hull(lo * tail[0, 1:] + (hi - lo) * x.reshape(-1, 2))


def joint(w, h, a, b, G):
    tail = np.vstack([np.c_[w, h][::-1].cumsum(0)[::-1], [0.0, 0.0, 0.0]])
    A = candidate(a, G, tail)
    B = candidate(b, G, tail)
    v = hull((A[:, None, :] - B[None, :, :]).reshape(-1, 2))
    z = v.sum(1)
    nxt = np.roll(v, -1, axis=0)
    hit = z * np.roll(z, -1) < 0
    lam = z[hit] / (z - np.roll(z, -1))[hit]
    x = np.vstack([v, v[hit] + lam[:, None] * (nxt[hit] - v[hit])])
    margin = np.min(x * np.array([1, -1]) * np.sign(a - b), axis=1)
    return v, x[margin.argmax()], float(margin.max())


def geometry(v, margin, a, b):
    x, y = v.T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    rectangle = np.ptp(v, axis=0).prod()
    assert 0 < area <= rectangle and abs(area - ConvexHull(v).volume) < 1.0e-10
    sign = np.sign(a - b)
    separate = min((sign * x).max(), (-sign * y).max())
    assert margin <= separate + 1e-8
    return len(v), area, rectangle, 1 - area / rectangle, margin, separate
