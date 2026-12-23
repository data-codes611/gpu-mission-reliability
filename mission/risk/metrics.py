import numpy as np
import pandas as pd

from mission.evaluation.cohorts import by_fold, weights


def feasibility(geo):
    rows = []
    for G, z in geo.groupby("gamma"):
        for fold, f in by_fold(z):
            frac = 100 * f.excluded
            err = abs(f.lp - f.polygon) * 1e12
            rows.append(
                [
                    G,
                    fold,
                    len(f),
                    f.vertices.mean(),
                    f.vertices.max(),
                    1e4 * f.rectangle.mean(),
                    1e4 * f.area.mean(),
                    frac.mean(),
                    frac.std(),
                    *frac.quantile([0.10, 0.90]).values,
                    err.mean(),
                    err.max(),
                ]
            )
    return pd.DataFrame(
        rows,
        columns="gamma fold pairs mean_vertices max_vertices rectangle joint excluded sd p10 p90 mean_gap max_gap".split(),
    )


def widths(hulls, p, cp):
    idx = ["i", "j"]
    meta = p[["i", "j", "fold"]]
    rows = []
    for G, z in hulls.groupby("gamma"):
        assert len(z) == 549 * 6 and not z.duplicated(idx + ["model", "mix"]).any()
        for b in [0, 1]:

            def span(f):
                a = f.groupby(idx)
                return a["high" + str(b)].max() - a["low" + str(b)].min()

            f = meta.set_index(idx).copy()
            keys = []
            for mix in ["learned", "equal"]:
                for model in ["structured", "fixed", "age"]:
                    key = mix + model
                    keys.append(key)
                    f[key] = span(z[(z.mix == mix) & (z.model == model)])
            f["M"] = span(z[z.mix == "learned"])
            f["L"] = span(z[z.model == "structured"])
            f["U"] = span(z)
            base = f.learnedstructured
            f["nodePart"] = (f.M - base + f.U - f.L) / 2
            f["lawPart"] = (f.L - base + f.U - f.M) / 2
            assert (f[["nodePart", "lawPart"]] >= -1e-10).all().all()
            np.testing.assert_allclose(f.nodePart + f.lawPart, f.U - base)
            check = cp.query("b==@b and gamma==@G").set_index(idx)
            for name, key in [("one", "learnedstructured"), ("three", "M"), ("six", "U")]:
                zz = check[check.set == name]
                np.testing.assert_allclose(f[key], (zz.high - zz.low).reindex(f.index))

            for fold, q in by_fold(f.reset_index()):
                vals = q.groupby("i")[keys + ["M", "L", "U", "nodePart", "lawPart"]].mean().mean()
                rows.append([G, b, fold, *(100 * vals).tolist()])

    return pd.DataFrame(
        rows,
        columns=[
            "gamma",
            "tolerance",
            "fold",
            *keys,
            "models",
            "weights",
            "combined",
            "model_part",
            "weight_part",
        ],
    )


def reversals(sensitivity, pairs):
    data = sensitivity.merge(
        pairs[["i", "j"]].assign(weight=weights(pairs)), on=["i", "j"], validate="many_to_one"
    )
    rows = []
    for g, x in data.groupby("gamma"):
        for model in ("m16", "mono", "mono_all"):
            idx = np.argsort(x[model].values)
            v = x[model].values[idx]
            thresholds = np.unique(np.r_[1e-7, v[v > 1e-7], 0.07])
            wt = np.r_[0, np.cumsum(x.weight.values[idx])]
            share = (1 - wt[np.searchsorted(v, thresholds, side="right")]).clip(0, 1)
            rows.append(pd.DataFrame(dict(gamma=g, model=model, margin=thresholds, share=share)))
    return pd.concat(rows, ignore_index=True)
