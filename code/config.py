"""Paths and constants for the corrected revision.

The revision is self-contained: all scripts read the data from the project
folder and write only under revision/results.  For a public release, point
DATA_ROOT at the downloaded datasets; see data/README.md.
"""
from pathlib import Path
import os

REVISION = Path(__file__).resolve().parent
PROJECT = REVISION.parent
DATA_ROOT = Path(os.environ.get("PIT_DATA_ROOT", PROJECT))

SYNTH_DIR = DATA_ROOT / "code_and_dataset" / "dataset"
ELLIPTIC_DIR = DATA_ROOT / "analysis" / "impl" / "data" / "elliptic"
AMLWORLD_DIR = DATA_ROOT / "analysis" / "impl" / "data" / "amlworld"
PAYSIM_DIR = DATA_ROOT / "analysis" / "impl" / "data" / "paysim"

RESULTS = REVISION / "results"
FIGURES = REVISION / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# Protocol constants
DELAY_ELLIPTIC = 2          # time steps; protocol assumption
DELAY_SYNTH_DAYS = 90       # days; protocol assumption
ALERT_ELLIPTIC = 0.05
ALERT_TXN = 0.005
SEEDS = (42, 43, 44)        # tabular / encoder seeds for the revision
