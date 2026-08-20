from __future__ import annotations

import torch

from kernel.config import RadialTimescales
from kernel.routing import RoutingConfig
from organism import FeatureFlags, Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, tensor_hex


def test_payload_sum_collision_is_not_a_hash_collision():
    a = torch.tensor([1.0, 0.0, -1.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    assert float(a.sum()) == float(b.sum())
    assert tensor_hex(a) != tensor_hex(b)


def test_hash_includes_future_causal_resource_and_permission_state():
    org = Organism(tiny_config(4))
    org.inject(torch.ones(4))
    org.run_ticks(3)
    baseline = complete_state_hash(org.kernel)

    org.kernel.resources.last_input_tick += 1
    assert complete_state_hash(org.kernel) != baseline
    org.kernel.resources.last_input_tick -= 1
    assert complete_state_hash(org.kernel) == baseline

    org.kernel.resources.signal_count += 1
    assert complete_state_hash(org.kernel) != baseline
    org.kernel.resources.signal_count -= 1

    org.kernel.resources.add_cpu(9.9)
    assert complete_state_hash(org.kernel) == baseline

    core = org.kernel.registry.require("Core-0")
    core.frozen = not core.frozen
    assert complete_state_hash(org.kernel) != baseline
    core.frozen = not core.frozen
    assert complete_state_hash(org.kernel) == baseline


def test_hash_includes_routing_config():
    fixed = Organism(tiny_config(4, routing=RoutingConfig(mode="fixed")))
    state = Organism(tiny_config(4, routing=RoutingConfig(mode="state")))
    pred = Organism(tiny_config(4, routing=RoutingConfig(mode="prediction")))
    sparse = Organism(tiny_config(4, routing=RoutingConfig(mode="sparse")))
    assert complete_state_hash(fixed.kernel) != complete_state_hash(state.kernel)
    assert complete_state_hash(state.kernel) != complete_state_hash(pred.kernel)
    assert complete_state_hash(fixed.kernel) != complete_state_hash(pred.kernel)
    assert complete_state_hash(sparse.kernel) != complete_state_hash(state.kernel)
    assert complete_state_hash(sparse.kernel) != complete_state_hash(fixed.kernel)


def test_inactive_upgrade_config_is_omitted_from_state_hash():
    a = Organism(tiny_config(3))
    b = Organism(tiny_config(3, radial=RadialTimescales(core_lr_scale=0.5)))
    assert complete_state_hash(a.kernel) == complete_state_hash(b.kernel)
    on_a = Organism(tiny_config(3, flags=FeatureFlags(radial_timescales=True)))
    on_b = Organism(
        tiny_config(
            3,
            flags=FeatureFlags(radial_timescales=True),
            radial=RadialTimescales(core_lr_scale=0.5),
        )
    )
    assert complete_state_hash(on_a.kernel) != complete_state_hash(on_b.kernel)
    assert complete_state_hash(on_a.kernel) != complete_state_hash(a.kernel)


def test_hash_includes_undrained_outputs():
    org = Organism(tiny_config(4))
    org.inject(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    org.run_ticks(10)
    assert org.kernel._last_outputs
    before = complete_state_hash(org.kernel)
    org.kernel.drain_outputs()
    assert complete_state_hash(org.kernel) != before
