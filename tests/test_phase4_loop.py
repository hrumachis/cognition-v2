"""Phase 4A: actuator/consequence loop.

Workbench results return as facts. Environment outcomes may return as
facts. External sockets have independent emit heads. No reward API, no
instruction transducer, no F/R/A comparison.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from environments.construction import ConstructionEnv
from kernel.signal import KERNEL_MODULE_ID, Signal
from kernel.sockets import ENV_OUTPUT, ENV_STATE, KERNEL_WORKBENCH, KERNEL_WORKBENCH_RESULT
from kernel.workbench import (
    FAILURE_DECODE,
    FAILURE_NONE,
    FAILURE_PERMISSION,
    WB_FACT_CONNECTION_DELTA,
    WB_FACT_CREATED_ID,
    WB_FACT_DECODE_VALID,
    WB_FACT_DIM,
    WB_FACT_EXECUTION_OK,
    WB_FACT_FAILURE_STAGE,
    WB_FACT_MODULE_DELTA,
    WB_FACT_OPCODE,
    WB_ID_SCALE,
    WB_OPCODE_SCALE,
    WB_STAGE_SCALE,
    WorkbenchResult,
    encode_workbench_fact,
)
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash
from substrate.binary_vm import (
    FIELD_MIDDLE,
    TYPE_SPHERE,
    Instruction,
    Opcode,
    encode_program,
)
from substrate.module import ActivationContext


def _wb_org(seed: int = 0, **flag_kw) -> Organism:
    return Organism(tiny_config(seed, flags=FeatureFlags(**flag_kw)))


def _submit_blob(org: Organism, blob: bytes) -> None:
    k = org.kernel
    payload = torch.tensor(
        [(b / 127.5) - 1.0 for b in blob], device=k.device, dtype=k.dtype
    )
    sig = Signal(
        id=k._signal_seq,
        source_module=org.output_module.id,
        source_socket="interface",
        destination_module=KERNEL_MODULE_ID,
        destination_socket=KERNEL_WORKBENCH,
        payload=payload,
        timestamp=k.clock,
        causal_activation_id=None,
    )
    k._signal_seq += 1
    k.scheduler.enqueue(sig)


def _queued_result(org: Organism) -> Signal | None:
    for sig in org.kernel.scheduler.snapshot_queue():
        if sig.source_socket == KERNEL_WORKBENCH_RESULT:
            return sig
    return None


def test_workbench_result_is_subscribe_only():
    org = _wb_org(workbench_create=True)
    out = org.output_module
    assert org.kernel.sockets.can_receive_external(out.id, KERNEL_WORKBENCH_RESULT)
    assert not org.kernel.sockets.can_emit_external(out.id, KERNEL_WORKBENCH_RESULT)


def test_successful_create_returns_fact_next_tick():
    org = _wb_org(workbench_create=True)
    before = len(org.kernel.registry)
    blob = encode_program(
        [Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))]
    )
    _submit_blob(org, blob)
    org.kernel.step()
    fact_sig = _queued_result(org)
    assert fact_sig is not None
    assert fact_sig.destination_module == org.output_module.id
    assert fact_sig.timestamp == org.kernel.clock
    payload = fact_sig.payload
    assert payload.numel() == WB_FACT_DIM
    assert float(payload[WB_FACT_DECODE_VALID]) == pytest.approx(1.0)
    assert float(payload[WB_FACT_EXECUTION_OK]) == pytest.approx(1.0)
    assert float(payload[WB_FACT_FAILURE_STAGE]) == pytest.approx(0.0)
    assert float(payload[WB_FACT_OPCODE]) == pytest.approx(
        float(Opcode.CREATE) / WB_OPCODE_SCALE
    )
    assert float(payload[WB_FACT_MODULE_DELTA]) == pytest.approx(1.0)
    assert float(payload[WB_FACT_CONNECTION_DELTA]) == pytest.approx(0.0)
    created = int(round(float(payload[WB_FACT_CREATED_ID]) * WB_ID_SCALE))
    assert created > 0
    assert created in org.kernel.registry
    assert len(org.kernel.registry) == before + 1
    traces = org.kernel.traces.of_kind("workbench_result")
    assert traces
    assert traces[-1].data.get("execution_ok") == pytest.approx(1.0)


def test_decode_failure_returns_fact_without_graph_change():
    org = _wb_org(workbench_create=True)
    before = len(org.kernel.registry)
    _submit_blob(org, b"\xff\x01\x00")
    org.kernel.step()
    fact_sig = _queued_result(org)
    assert fact_sig is not None
    payload = fact_sig.payload
    assert float(payload[WB_FACT_DECODE_VALID]) == pytest.approx(0.0)
    assert float(payload[WB_FACT_EXECUTION_OK]) == pytest.approx(0.0)
    assert float(payload[WB_FACT_FAILURE_STAGE]) == pytest.approx(
        FAILURE_DECODE / WB_STAGE_SCALE
    )
    assert float(payload[WB_FACT_MODULE_DELTA]) == pytest.approx(0.0)
    assert len(org.kernel.registry) == before


def test_permission_failure_is_a_fact_not_a_crash():
    org = _wb_org(workbench_create=True)
    blob = encode_program(
        [Instruction(Opcode.CREATE, (TYPE_SPHERE, 100_000, FIELD_MIDDLE))]
    )
    _submit_blob(org, blob)
    org.kernel.step()
    fact_sig = _queued_result(org)
    assert fact_sig is not None
    payload = fact_sig.payload
    assert float(payload[WB_FACT_DECODE_VALID]) == pytest.approx(1.0)
    assert float(payload[WB_FACT_EXECUTION_OK]) == pytest.approx(0.0)
    assert float(payload[WB_FACT_FAILURE_STAGE]) == pytest.approx(
        FAILURE_PERMISSION / WB_STAGE_SCALE
    )
    assert float(payload[WB_FACT_MODULE_DELTA]) == pytest.approx(0.0)


def test_workbench_result_has_no_reward_fields():
    result = WorkbenchResult("CREATE", True, "created", created_id=3)
    assert not hasattr(result, "reward")
    assert not hasattr(result, "utility")
    assert not hasattr(result, "good")
    assert "reward" not in result.__dataclass_fields__
    org = _wb_org()
    assert not hasattr(org.kernel, "reward")
    assert not hasattr(org.kernel, "utility")
    fact = encode_workbench_fact(
        [result],
        module_delta=1,
        connection_delta=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert fact.numel() == WB_FACT_DIM
    # Layout is occurrence facts. Index 2 is execution_ok, not a score.
    assert float(fact[WB_FACT_EXECUTION_OK]) == pytest.approx(1.0)
    assert float(fact[WB_FACT_FAILURE_STAGE]) == pytest.approx(
        FAILURE_NONE / WB_STAGE_SCALE
    )


def test_external_actuators_are_independent_identity_heads():
    org = Organism(tiny_config(0))
    out = org.output_module
    n = out.n_points
    assert ENV_OUTPUT in out.act_gain
    assert KERNEL_WORKBENCH in out.act_gain
    assert torch.allclose(out.act_gain[ENV_OUTPUT], torch.ones(n))
    assert torch.allclose(out.act_gain[KERNEL_WORKBENCH], torch.ones(n))
    out.H = torch.tensor([0.5, -0.25, 0.1, 0.0], dtype=out.dtype)
    y_env = out.payload_for(ENV_OUTPUT)
    y_wb = out.payload_for(KERNEL_WORKBENCH)
    y_internal = out.payload_for("interface")
    assert torch.allclose(y_env, out.H)
    assert torch.allclose(y_wb, out.H)
    assert torch.allclose(y_internal, out.H)
    out.act_gain[KERNEL_WORKBENCH] = -torch.ones(n, dtype=out.dtype)
    y_wb2 = out.payload_for(KERNEL_WORKBENCH)
    y_env2 = out.payload_for(ENV_OUTPUT)
    assert torch.allclose(y_wb2, -out.H)
    assert torch.allclose(y_env2, out.H)
    assert not torch.equal(y_env2, y_wb2)
    ctx = ActivationContext(
        tick=0,
        dt=1,
        allowed_destinations=(
            (KERNEL_MODULE_ID, ENV_OUTPUT),
            (KERNEL_MODULE_ID, KERNEL_WORKBENCH),
            (1, "interface"),
        ),
    )
    out._pending_x = torch.zeros(n, dtype=out.dtype)
    reqs = out.activate([], ctx)
    by_sock = {r.destination_socket: r.payload for r in reqs}
    assert ENV_OUTPUT in by_sock
    assert KERNEL_WORKBENCH in by_sock
    assert "interface" in by_sock
    assert not torch.equal(by_sock[ENV_OUTPUT], by_sock[KERNEL_WORKBENCH])
    assert torch.equal(by_sock["interface"], out.H)


def test_construction_payload_is_parity_target_not_hit():
    env = ConstructionEnv(seed=1, input_size=4, n_bits=2, length=4)
    env.reset()
    parity = int(env.bits[0].sum().item()) % 2
    pos = torch.ones(4)
    neg = -torch.ones(4)
    e_pos = env.receive(pos)
    e_neg = env.receive(neg)
    assert e_pos[0].payload is not None
    assert e_neg[0].payload is not None
    assert torch.equal(e_pos[0].payload, e_neg[0].payload)
    width = max(1, 4 // (2 + 1))
    expected = 1.0 if parity else -1.0
    assert float(e_pos[0].payload[:width].mean()) == pytest.approx(expected)
    assert e_pos[0].data["hit"] is not e_neg[0].data["hit"]
    assert e_pos[0].data["parity"] == parity
    assert "reward" not in e_pos[0].data
    assert e_pos[0].kind == "task_outcome"


def test_simulate_injects_env_state_to_output():
    org = Organism(tiny_config(2))
    env = ConstructionEnv(seed=2, input_size=4, n_bits=2, length=1)
    from main import simulate

    simulate(org, env, ticks=1, inner=6)
    assert env.seen >= 1
    queued = [
        sig
        for sig in org.kernel.scheduler.snapshot_queue()
        if sig.source_socket == ENV_STATE
    ]
    assert queued
    assert all(sig.destination_module == org.output_module.id for sig in queued)


def test_inject_state_enqueues_env_state_for_output():
    org = Organism(tiny_config(3))
    fact = torch.tensor([1.0, -1.0, 0.0, 0.0])
    org.inject_state(fact)
    queued = [
        sig
        for sig in org.kernel.scheduler.snapshot_queue()
        if sig.source_socket == ENV_STATE
    ]
    assert len(queued) == 1
    assert queued[0].destination_module == org.output_module.id
    assert torch.allclose(queued[0].payload[:4], fact)


def test_workbench_result_twins_match(tmp_path: Path):
    flags = FeatureFlags(workbench_create=True)
    live = Organism(tiny_config(4, flags=flags))
    blob = encode_program(
        [Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))]
    )
    _submit_blob(live, blob)
    live.kernel.step()
    assert _queued_result(live) is not None
    ckpt = tmp_path / "p4a.pt"
    live.checkpoint(ckpt)
    restored = Organism(tiny_config(4, flags=flags))
    restored.restore(ckpt)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    live.run_ticks(3)
    restored.run_ticks(3)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    for module in live.kernel.registry:
        other = restored.kernel.registry.require(module.name)
        assert torch.equal(module.H, other.H), module.name
        if hasattr(module, "act_gain"):
            assert set(module.act_gain) == set(other.act_gain)
            for socket_name, weight in module.act_gain.items():
                assert torch.equal(weight, other.act_gain[socket_name])


def test_actuator_heads_survive_checkpoint(tmp_path: Path):
    live = Organism(tiny_config(5))
    out = live.output_module
    n = out.n_points
    out.act_gain[ENV_OUTPUT] = torch.ones(n) * 0.5
    out.act_bias[ENV_OUTPUT] = torch.ones(n) * 0.1
    ckpt = tmp_path / "act.pt"
    live.checkpoint(ckpt)
    restored = Organism(tiny_config(5))
    restored.restore(ckpt)
    other = restored.output_module
    assert torch.allclose(other.act_gain[ENV_OUTPUT], torch.ones(n) * 0.5)
    assert torch.allclose(other.act_bias[ENV_OUTPUT], torch.ones(n) * 0.1)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
