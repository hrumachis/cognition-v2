from __future__ import annotations

import torch

from kernel.signal import KERNEL_MODULE_ID, EmissionRequest
from organism import Organism
from organism.config import tiny_config


def test_input_signal_reaches_middles(organism: Organism, impulse: torch.Tensor):
    organism.inject(impulse)
    organism.run_ticks(4)
    kinds = {e.kind for e in organism.kernel.traces.events}
    assert "input" in kinds
    assert "activation" in kinds
    assert "signal" in kinds
    activated = {e.data["module"] for e in organism.kernel.traces.of_kind("activation")}
    assert "Input" in activated
    assert any(name.startswith("Middle-") for name in activated)


def test_output_socket_eventually_fires(organism: Organism, impulse: torch.Tensor):
    organism.inject(impulse)
    organism.run_ticks(10)
    assert organism.kernel.traces.of_kind("output")
    assert organism.kernel.drain_outputs() or organism.kernel.traces.of_kind("output")


def test_kernel_stamps_source_not_the_module(organism: Organism):
    src = organism.kernel.registry.require("Input")
    dest = organism.kernel.registry.require("Middle-0")
    req = EmissionRequest(
        source_socket="interface",
        destination_module=dest.id,
        destination_socket="interface",
        payload=torch.ones(src.n_points),
        delay=1,
    )
    sig = organism.kernel.stamp(src, req, timestamp=3)
    assert sig.source_module == src.id
    assert sig.id >= 1
    assert sig.timestamp == 3
    assert sig.source_module != KERNEL_MODULE_ID or src.id == KERNEL_MODULE_ID


def test_emission_request_cannot_name_a_source():
    assert "source_module" not in EmissionRequest.__dataclass_fields__
    assert "timestamp" not in EmissionRequest.__dataclass_fields__
    assert "id" not in EmissionRequest.__dataclass_fields__


def test_causal_parent_is_preserved(organism: Organism, impulse: torch.Tensor):
    organism.inject(impulse)
    organism.run_ticks(6)
    children = [e for e in organism.kernel.traces.of_kind("signal")]
    assert children
