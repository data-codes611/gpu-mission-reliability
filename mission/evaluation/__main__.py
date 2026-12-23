import pandas as pd
import torch

from mission.decision.certificates import certificates
from mission.decision.regret import regret
from mission.evaluation.bootstrap import bootstrap
from mission.evaluation.cohorts import availability, cohorts, contributions
from mission.evaluation.forecast import forecasts
from mission.evaluation.pairs import pairs
from mission.evaluation.scores import scores
from mission.inputs.alerts import alerts
from mission.inputs.events import ALL, repairs
from mission.replay.costs import choices, excess_loss
from mission.replay.delay import delay
from mission.replay.duration import duration, peer_counts
from mission.risk.envelopes import envelopes, verify_geometry
from mission.risk.metrics import feasibility, reversals, widths
from mission.risk.shocks import peer_shocks, susceptibility
from mission.settings import OUTPUT


def save(frame, name):
    path = OUTPUT / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


def evaluate():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    save(alerts(), "alerts")
    d = pd.read_csv(save(repairs(), "repairs"))
    pred = pd.read_csv(save(forecasts(d), "forecasts"))
    save(scores(pred), "scores")
    test = pred[pred.h == 7]
    q = d.loc[test.i].reset_index(drop=True)
    assert len(q) == 188 and (q.gap.le(7).values == test.y).all()
    p = pd.read_csv(save(pairs(d, q), "pairs"))
    print("Eligible returns", len(q), "candidate pairs", len(p))

    sets = cohorts(p)
    save(availability(test, sets), "availability")
    save(contributions(sets), "contributions")
    same = p[p.same].reset_index(drop=True)
    save(bootstrap(test), "bootstrap")
    all_spells = pd.read_csv(save(ALL, "outages"))
    save(duration(d, same, all_spells), "duration")
    save(peer_counts(same), "peer_counts")
    save(delay(d, q, all_spells), "delay")
    save(peer_shocks(), "peer_shocks")
    save(susceptibility(), "susceptibility")
    save(excess_loss(d, same), "excess_loss")
    save(choices(same), "choices")
    bounds, sens = envelopes(d, same)
    sens = pd.read_csv(save(sens, "sensitivity"))
    geo, witness = verify_geometry(d, same, sens)
    save(witness, "frontier")
    geo = pd.read_csv(save(geo, "geometry"))
    bounds = pd.read_csv(save(bounds, "envelopes"))

    save(feasibility(geo), "feasibility")
    save(reversals(sens, same), "reversals")
    cert, actions, steps = certificates(bounds, same)
    save(cert, "certificates")
    save(steps, "switching")
    save(actions, "actions")
    save(widths(bounds, same, actions), "widths")
    save(regret(actions, d, same), "regret")


if __name__ == "__main__":
    evaluate()
