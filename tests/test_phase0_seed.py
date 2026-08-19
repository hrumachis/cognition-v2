from __future__ import annotations

import torch

from organism import Organism, OrganismConfig
from substrate.connections import harmonic_ratio


def test_laptop_seed_is_harmonic_and_protected():
    org = Organism(OrganismConfig(seed=0, telemetry_period=10_000))
    names = {m.name: m for m in org.kernel.registry}
    assert names["Core-0"].n_points == 100
    assert names["Middle-0"].n_points == 200
    assert names["Middle-2"].n_points == 500
    assert names["Input"].n_points == 100
    assert names["Output"].n_points == 100
    assert names["Meta-0"].n_points == 100
    assert all(names[f"Core-{i}"].protected for i in range(3))

    for conn in org.kernel.connections:
        assert harmonic_ratio(conn.source_n, conn.dest_n) == conn.fan_ratio

    # 200↔500 is not Topology A; the seed must not install those edges.
    m200 = {m.id for m in org.kernel.registry if m.name.startswith("Middle-") and m.n_points == 200}
    m500 = {m.id for m in org.kernel.registry if m.name.startswith("Middle-") and m.n_points == 500}
    for conn in org.kernel.connections:
        ends = {conn.source_id, conn.dest_id}
        assert not (ends & m200 and ends & m500)

    org.inject(torch.ones(100) * 0.5)
    org.run_ticks(8)
    assert org.kernel.traces.of_kind("output")
    for module in org.kernel.registry:
        assert torch.isfinite(module.H).all()
