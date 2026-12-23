import hashlib

import numpy as np
import pandas as pd

from mission.settings import DATA


# LLM Training Alert Trace, Hua Ding et al., ByteDance Research, CC BY 4.0
# https://doi.org/10.1145/3803437.3805245
# https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace
# https://creativecommons.org/licenses/by/4.0/
def parquet(stem, digest):
    path = DATA / "bytedance" / f"{stem}.parquet"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return pd.read_parquet(path)


def alerts():
    jobs = parquet("jobs", "efd4013a9e48514485b22e6e839b09f28716d92144f8d36375792c4115ee042c")
    e = parquet("events", "1c68d1229f0cdd55ac40748f2df65a99e5a5af7b9ba68fff13503ca07f416fc6")
    time = pd.to_datetime(e.event_time)
    first = time.groupby(e.job_id).min()
    e["secs"] = (time - first.loc[e.job_id].values).dt.total_seconds()
    hours = (
        (pd.to_datetime(jobs.set_index("job_id").end_time) - first).dt.total_seconds().sort_values()
    )
    e["rank"] = e.job_id.map(dict(zip(hours.index, np.arange(len(hours)))))
    u = e.drop_duplicates(["job_id", "ip", "event_time", "event"])
    assert (len(e), len(u), len(hours)) == (344175, 69216, 98)

    edges = np.linspace(0, np.log10(1 + hours.max()) + 1e-8, 156)
    rows = []
    for title, frame in [("raw", e), ("deduplicated", u)]:
        val = np.histogram2d(frame["rank"], np.log10(1 + frame.secs), bins=[np.arange(99), edges])[
            0
        ]
        i, j = np.nonzero(val)
        assert val.sum() == len(frame)
        rows.append(
            pd.DataFrame(
                dict(
                    series=title,
                    rank=i + 1,
                    job=hours.index.values[i],
                    left_sec=10 ** edges[j] - 1,
                    right_sec=10 ** edges[j + 1] - 1,
                    alerts=val[i, j].astype(int),
                )
            )
        )
    return pd.concat(rows, ignore_index=True)
