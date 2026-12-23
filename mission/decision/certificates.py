import numpy as np
import pandas as pd

from mission.evaluation.cohorts import weights

COST = [0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30]


def certificates(r, pairs):
    summary = []
    actions = []
    steps = []
    for G, t in r.groupby("gamma"):
        subset = t[t.mix == "learned"]
        for name, w in [
            ("one", subset[subset.model == "structured"]),
            ("two", subset[subset.model != "age"]),
            ("three", subset),
            ("six", t),
        ]:
            R = w.groupby(["i", "j"]).agg(dict(low0="min", low1="min", high0="max", high1="max"))
            q = pairs.merge(R.reset_index(), on=["i", "j"], validate="one_to_one")
            wt = weights(q)
            for b in [0, 1]:
                lo = q["low" + str(b)]
                hi = q["high" + str(b)]
                real = q["true" + str(b)]
                assert np.all(lo <= hi + 1e-9)
                if G == 2 and name == "six":
                    limit = 0.10 if b else 0.30
                    costs = np.unique(np.clip(np.r_[0, lo, hi, limit], 0, limit))
                    mid = (costs[:-1] + costs[1:]) / 2
                    left = wt.values @ (lo.values[:, None] > mid)
                    right = wt.values @ (hi.values[:, None] < mid)
                    assert (
                        np.all(left + right < 1 + 1.0e-10)
                        and np.all(np.diff(right) >= -1e-10)
                        and np.all(np.diff(left) <= 1e-10)
                    )
                    steps.append(
                        pd.DataFrame(
                            dict(
                                b=b,
                                cost_left=costs[:-1],
                                cost_right=costs[1:],
                                readmit=right,
                                swap=left,
                                undecided=1 - left - right,
                            )
                        )
                    )
                for c in COST:
                    switch = lo > c + 1e-9
                    keep = hi < c - 1e-9
                    undecided = ~(switch | keep)
                    A = (hi - c).clip(lower=0)
                    B = (c - lo).clip(lower=0)
                    det = (A > B).astype(float)
                    mix = (A / (A + B).replace(0, np.nan)).fillna(0.0)
                    det_reg = np.minimum(A, B)
                    rand_reg = mix * B
                    assert (rand_reg <= det_reg + 1e-8).all() and np.allclose(
                        rand_reg, (1 - mix) * A
                    )
                    y = [
                        switch,
                        keep,
                        undecided,
                        det_reg,
                        rand_reg,
                        det,
                        mix,
                        det * (c - real),
                        mix * (c - real),
                        switch * (c - real),
                    ]
                    summary.append(
                        [G, name, b, c, *[wt @ z.astype(float) for z in y], min(0, c - wt @ real)]
                    )
                    if (b, c) in [(0, 0.1), (1, 0.025)]:
                        actions.append(
                            pd.DataFrame(
                                dict(
                                    i=q.i,
                                    j=q.j,
                                    gamma=G,
                                    b=b,
                                    c=c,
                                    set=name,
                                    low=lo,
                                    high=hi,
                                    keep=keep,
                                    swap=switch,
                                    ambiguous=undecided,
                                    det=det,
                                    mix=mix,
                                )
                            )
                        )
    s = pd.DataFrame(
        summary,
        columns="gamma scope b cost swap keep unresolved det_reg mix_reg det_rate mix_rate det_ex_keep mix_ex_keep cert_ex_keep static_ex_keep".split(),
    )

    assert np.max(np.abs(s.swap + s.keep + s.unresolved - 1)) < 1e-9
    check = s.pivot(index=["gamma", "b", "cost"], columns="scope", values="unresolved")[
        ["one", "two", "three", "six"]
    ]
    assert (check.diff(axis=1).fillna(0) > -1e-9).all().all()
    return s, pd.concat(actions, ignore_index=True), pd.concat(steps, ignore_index=True)
