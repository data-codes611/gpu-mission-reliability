import numpy as np
import pandas as pd

from mission.models.peers import background
from mission.risk.geometry import geometry, hull, joint
from mission.risk.sensitivity import margins, supdiff


def states(D, q, cut):
    tr = D[D.t < cut]
    hist = tr[(tr.N >= 65) & (tr.t + 7 <= cut) & tr.up]
    ws, pm, _ = background(tr, q.t.values, cut)
    rates, ix = np.unique(np.r_[(hist.F7 / hist.N).values, 0.005, 0.12], return_inverse=True)
    agg = np.eye(len(rates))[ix]
    return hist, ws, pm, agg


def aggregate(w, pm, agg):
    # Coalesce equal peer failure rates while retaining both pivotal masses.
    W = w @ agg
    H = ((w[:, :, None] * pm[None, :, :2]).transpose(0, 2, 1) @ agg).transpose(0, 2, 1)
    return W, H


def envelopes(D, pairs):
    rows = []
    pieces = []
    for cut, q in pairs.groupby("fold"):
        hist, ws, pm, agg = states(D, q, cut)
        pieces.extend(margins(q, hist, ws["learned"], agg))
        for mix, w in ws.items():
            W, H = aggregate(w, pm, agg)
            for t, j, h in zip(q.itertuples(), W, H):
                use = j > 0
                for G in (2, 4):
                    for name in ("structured", "fixed", "age"):
                        a, b = getattr(t, name + "A"), getattr(t, name + "B")
                        v, _, _ = joint(j[use], h[use], a, b, G)
                        rows.append([t.i, t.j, mix, name, G, *v.min(0), *v.max(0)])
        print("Fold", cut, "matched pairs", len(q))
    sens = pd.concat(pieces, ignore_index=True)
    cols = ["m16", "mono", "mono_all"]
    assert (
        (sens.sort_values("gamma").groupby(["i", "j"])[cols].diff().fillna(0) > -1e-7).all().all()
    )
    bounds = pd.DataFrame(rows, columns="i j mix model gamma low0 low1 high0 high1".split())
    return bounds, sens


def verify_geometry(D, pairs, sensitivity):
    # Independently batch both sensitivity levels for the polygon check.
    tests = sensitivity[sensitivity.gamma.isin([2, 4])][["i", "j", "gamma", "mono"]]
    q = pairs.merge(tests, on=["i", "j"], validate="one_to_many")
    anchor = (
        q[(q.gamma == 2) & ((q.structuredA - q.structuredB).abs() > 0.01)]
        .nlargest(1, "mono")
        .iloc[0]
    )
    checks = []
    for cut, f in q.groupby("fold"):
        _, ws, pm, agg = states(D, f, cut)
        w = ws["learned"]
        W, H = aggregate(w, pm, agg)
        for t, j, h in zip(f.itertuples(), W, H):
            a, b = t.structuredA, t.structuredB
            v, best, margin = joint(j, h, a, b, t.gamma)
            checks.append([t.i, t.j, t.gamma, cut, *geometry(v, margin, a, b), *best, a, b, t.mono])
            if t.i == anchor.i and t.j == anchor.j and t.gamma == 2:
                witness = frontier(j, h / j[:, None], a, b, t.mono)
    geo = pd.DataFrame(
        checks,
        columns="i j gamma fold vertices area rectangle excluded polygon separate best0 best1 p q lp".split(),
    )
    assert len(geo) == 1098 and abs(geo.lp - geo.polygon).max() < 1e-10
    assert ((geo.lp > 1e-7) == (geo.separate > 1e-7)).all()
    assert ((geo.lp > 1e-7) == (geo.polygon > 1e-7)).all()
    return geo, witness


def frontier(w, h, a, b, lp):
    pt = (a - b) * (w @ h)
    diff = h[:, None, :] - h[None, :, :]
    ang = np.arctan2(diff[:, :, 1], diff[:, :, 0]).ravel() + np.pi / 2
    theta = np.unique(np.mod(np.r_[ang, ang + np.pi], 2 * np.pi))
    mid = 0.5 * (theta + np.r_[theta[1:], theta[0] + 2 * np.pi])
    score = np.c_[np.cos(mid), np.sin(mid)] @ h.T
    rows = []
    for G in [2, 4, 8]:
        u = supdiff(
            score,
            np.broadcast_to(w, score.shape),
            np.full(len(score), a),
            np.full(len(score), b),
            G,
        )
        v = hull((u * w) @ h)
        mono, best, m = joint(w, h * w[:, None], a, b, G)
        if G == 2:
            assert np.isclose(m, lp)
        for name, s in [
            ("box", v),
            ("monotone", mono),
            ("independent", pt[None, :]),
            ("maximin", best[None, :]),
        ]:
            rows.append(pd.DataFrame(dict(gamma=G, model=name, D0=s[:, 0], D1=s[:, 1])))
    return pd.concat(rows, ignore_index=True)
