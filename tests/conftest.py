import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ecodefender.data import make_splits, synthetic_dataset  # noqa: E402
from ecodefender.smoke import SYNTH_CFG  # noqa: E402


@pytest.fixture(scope="session")
def splits():
    return make_splits(synthetic_dataset(3000, 9000, seed=3), SYNTH_CFG, seed=0)
