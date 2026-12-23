import torch

from mission.settings import CHECKPOINTS, SEEDS
from mission.training import attention, hazard, peers


def train():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    CHECKPOINTS.mkdir(exist_ok=True, parents=True)
    for module in (attention, hazard, peers):
        for seed in SEEDS:
            module.fit(seed)


if __name__ == "__main__":
    train()
