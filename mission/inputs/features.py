import numpy as np


def features(c, dur, n, prev, short, same):
    x = np.stack(
        [np.log1p(np.minimum(dur, 60)) / 2, np.log1p(n), np.log1p(prev) / 4, np.log1p(short), same],
        axis=-1,
    )
    return np.concatenate([np.eye(6)[np.asarray(c, int)], x], axis=-1).astype("float32")


def X(d):
    return features(
        d.cls.values,
        d.repair.values,
        d.nprev.values,
        d.prev.values,
        d.shortprev.values,
        d.same.values,
    )
