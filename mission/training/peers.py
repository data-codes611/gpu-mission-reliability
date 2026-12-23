import time

import numpy as np
import torch
from scipy.special import expit

from mission.models.peers import MixingLaw
from mission.settings import CHECKPOINTS


def draw(rng, b=56, n=68):
    # Unknown association can have either sign; a state shift can change the event rate.
    z = rng.standard_normal
    age = rng.uniform(7, 300, (b, n))
    age.sort(axis=1)
    use = rng.integers(12, n + 1, (b, 1))
    base = -4 + 0.9 * z((b, 1))
    shockp = rng.uniform(0, 0.18, (b, 1))
    amp = rng.uniform(0.3, 2.7, (b, 1))
    shift = z((b, 1)) * 1.15 * (rng.random((b, 1)) < 0.55)
    old = np.concatenate([age, np.zeros((b, 1))], axis=1) > rng.uniform(1, 250, (b, 1))
    shock = rng.random((b, n + 1)) < shockp
    level = old * shift + shock * amp
    theta = expit(base + level + 0.45 * z((b, n + 1)))
    mark = expit(-1.7 + 0.75 * z((b, 1)) + rng.uniform(-1.35, 1.35, (b, 1)) * level)
    y = rng.binomial(1, mark)
    size = rng.integers(70, 235, (b, n))
    f = rng.binomial(size, theta[:, :n])
    rate = f / size
    age[np.arange(n)[None, :] >= use] = 1001
    m = rng.choice([4, 8, 16, 32, 64])
    actual = rng.binomial(m, theta[:, -1])

    def pad(x, a):
        return torch.tensor(np.c_[x, np.tile(a, (b, 1))], dtype=torch.float32)

    # The binomial count likelihood at the query is a scalable training approximation.
    # Inference projects the original (N,F) pairs without replacement.
    age = pad(age, [-0.5, -0.5])
    obs = pad(y[:, :n], [0.5, 0.5])
    rates = pad(rate, [0.005, 0.12])
    k = torch.tensor(actual[:, None], dtype=torch.float32)
    r = rates.clamp(1e-7, 1 - 1e-7)
    logpm = (
        k * r.log()
        + (m - k) * (1 - r).log()
        + torch.lgamma(torch.tensor(m + 1.0))
        - torch.lgamma(k + 1)
        - torch.lgamma(m - k + 1)
    )
    return age, obs, rates, logpm.exp(), torch.as_tensor(y[:, -1], dtype=torch.long)


def fit(seed):
    rng = np.random.default_rng(77000 + seed)
    torch.manual_seed(seed)
    model = MixingLaw()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1200, eta_min=0.0002)
    trace = []
    t = time.time()
    for i in range(1200):
        age, y, r, pr, idx = draw(rng)
        ww = model(age, y, r)[torch.arange(len(idx)), idx]
        loss = -((ww * pr).sum(1).clamp_min(1e-15)).log().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        trace.append(loss.item())
    assert np.isfinite(trace).all()
    torch.save(model.state_dict(), CHECKPOINTS / f"peers_{seed}.pt")
    print("peers", seed, np.mean(trace[-100:]), round(time.time() - t, 2), flush=True)
