import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from mission.settings import DATA, H

# InfiniteHBD-Trace, C. Shou et al., StepFun, Apache-2.0
# https://doi.org/10.1145/3718958.3750468
# https://github.com/stepfun-ai/InfiniteHBD-Trace
raw = (DATA / "infinitehbd" / "fault_trace.json").read_bytes().replace(b"\r\n", b"\n")
assert (
    hashlib.sha256(raw).hexdigest()
    == "5871b881b341c9526223c025eda3a9bd2f0f875cf8d53441688ccd953e11b80d"
)
src = json.loads(raw)
END = src[-1]["event_time"]
classes = ["GPU", "Parameter Plane Cable", "NIC", "Fan", "Power Supply", "other"]


def tickets():
    pending = {}
    entries = []
    assert src == sorted(src, key=lambda v: v["event_time"])
    for r in src:
        f = r["fault_type"]
        key = (r["node_id"], *map(f.get, ["Level", "Class", "Desc"]))
        t = r["event_time"]
        if r["event_type"] == "fault_start":
            assert key not in pending
            pending[key] = t
        else:
            assert r["event_type"] == "fault_end"
            s = pending.pop(key)
            assert s <= t <= END
            entries.append((key[0], s, t, *key[1:]))
    assert not pending and len(entries) == 584
    df = (
        pd.DataFrame(entries, columns=["node", "a", "t", "level", "kind", "detail"])
        .sort_values(["a", "t"])
        .reset_index(drop=True)
    )
    assert df.node.nunique() == 231
    return df


rawdf = tickets()


def intervals(mode):
    df = rawdf
    if mode == "hw":
        df = df[df.level == "Hardware Failure"]
    else:
        assert mode == "all"
    rows = []
    for node, z in df.groupby("node"):
        runs = []
        for f in z.itertuples():
            if runs and f.a <= runs[-1][2]:
                runs[-1][2] = max(runs[-1][2], f.t)
                runs[-1][-1] += 1
            else:
                runs.append([node, f.a, f.t, f.kind, f.detail, 1])
        rows.extend(runs)
    d = (
        pd.DataFrame(rows, columns=["node", "a", "t", "kind", "detail", "tickets"])
        .sort_values("t")
        .reset_index(drop=True)
    )
    g = d.groupby("node")
    d["gap"] = g.a.shift(-1) - d.t
    d["prev"] = d.a - g.t.shift(1)
    d["nprev"] = g.cumcount()
    d["shortprev"] = g["prev"].transform(lambda x: x.le(7).cumsum())
    d["same"] = (g.kind.shift() == d.kind).astype(int)
    d["repair"] = d.t - d.a
    d["cls"] = [classes.index(k) if k in classes else 5 for k in d.kind]
    d["prev"] = d.prev.fillna(0.0)
    d["gap"] = d.gap.fillna(np.inf)
    d["age"] = END - d.t
    d["i"] = d.index
    assert (d.gap > 0).all()
    return d


ALL = intervals("all")


def roster(d, t, who, h):
    # Ever observed and currently up. All-cause unavailability excludes non-hardware shutdowns.
    up = set(ALL.node[ALL.t <= t]) - set(ALL.node[(ALL.a <= t) & (ALL.t > t)])
    others = up - {who}
    failed = others.intersection(d.node[(d.a > t) & (d.a <= t + h)])
    return who in up, len(others), len(failed)


def annotate(d):
    d = d.copy()
    for h in H:
        vals = [roster(d, r.t, r.node, h) for r in d.itertuples()]
        d[["up", "N", "F" + str(h)]] = pd.DataFrame(vals, index=d.index)
    d["fold"] = 35 * (d.t // 35).astype(int)
    return d


def hyper(d, m=16, h=7):
    n = d.N.to_numpy()
    f = d["F" + str(h)].to_numpy()
    assert (n >= m).all() and (n >= f).all()
    mass = hypergeom.pmf(np.arange(m + 1)[None, :], n[:, None], f[:, None], m)
    assert np.allclose(mass.sum(1), 1)
    return mass


def repairs():
    d = annotate(intervals("hw"))
    z = d[d.age >= 7]
    assert (len(d), len(z), z.gap.le(7).sum()) == (297, 292, 52)
    assert np.array_equal(d.index, d.i)
    return d
