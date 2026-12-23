from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
CHECKPOINTS = OUTPUT / "checkpoints"
H = np.array([1, 3, 7, 30])
CUTS = np.arange(140, 316, 35)
SEEDS = (11, 22, 33, 44, 55)
