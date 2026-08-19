from __future__ import annotations

import pytest
import torch

from organism import Organism
from organism.config import tiny_config


@pytest.fixture
def organism() -> Organism:
    return Organism(tiny_config(seed=0))


@pytest.fixture
def impulse() -> torch.Tensor:
    return torch.tensor([1.0, 0.0, -0.5, 0.25])
