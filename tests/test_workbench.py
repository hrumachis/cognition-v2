from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kernel.errors import PermissionDenied
from kernel.sockets import KERNEL_WORKBENCH
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash
from substrate.binary_vm import (
    FIELD_MIDDLE,
    TYPE_SPHERE,
    Instruction,
    Opcode,
    decode_program,
    encode_program,
    encode_weight,
    payload_to_blob,
)
from substrate.module import ActivationContext
from substrate.program_module import ProgramModule


def _wb_org(**flag_kw) -> Organism:
    return Organism(tiny_config(0, flags=FeatureFlags(**flag_kw)))


def test_malformed_blob_does_not_raise():
    org = _wb_org(workbench_create=True)
    results = org.kernel.workbench.execute_blob(b"\xff\x01\x00")
    assert results
    assert results[0].ok is False
    truncated = org.kernel.workbench.execute_blob(b"\x01")
    assert truncated[0].ok is False
    empty = org.kernel.workbench.execute_blob(b"")
    assert empty[0].ok is False
    assert decode_program(b"\x00\x02\xff", strict=False) == []


def test_neural_payload_roundtrips_to_workbench_bytes():
    blob = encode_program([Instruction(Opcode.INSPECT, (3,))])
    neural = torch.tensor([(b / 127.5) - 1.0 for b in blob], dtype=torch.float32)
    assert payload_to_blob(neural) == blob
    recovered = decode_program(payload_to_blob(neural))
    assert recovered[0].opcode is Opcode.INSPECT
    assert recovered[0].args == (3,)


def test_workbench_socket_routes_when_clone_enabled():
    org = _wb_org(workbench_clone=True)
    dests = org.kernel._external_destinations(org.output_module)
    assert any(sock == KERNEL_WORKBENCH for _, sock in dests)
    off = Organism(tiny_config(1))
    dests_off = off.kernel._external_destinations(off.output_module)
    assert not any(sock == KERNEL_WORKBENCH for _, sock in dests_off)


def test_duplicate_edges_are_rejected():
    org = _wb_org(workbench_create=True, workbench_connect=True)
    a = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    b = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    first = org.kernel.submit_workbench(
        Instruction(Opcode.CONNECT, (a.created_id, b.created_id, encode_weight(0.2)))
    )
    assert first.ok, first.detail
    second = org.kernel.submit_workbench(
        Instruction(Opcode.CONNECT, (a.created_id, b.created_id, encode_weight(0.4)))
    )
    assert second.ok is False
    assert "duplicate" in second.detail.lower()
    src = org.kernel.registry.get(a.created_id)
    dst = org.kernel.registry.get(b.created_id)
    try:
        org.kernel.connect(src, dst, weight=0.1, initial=False)
        raise AssertionError("kernel.connect should refuse a duplicate")
    except PermissionDenied:
        pass


def test_program_control_state_survives_checkpoint(tmp_path: Path):
    program = encode_program(
        [
            Instruction(Opcode.DELAY, (2,)),
            Instruction(Opcode.HALT, ()),
        ]
    )
    flags = FeatureFlags(workbench_compose=True)
    live = Organism(tiny_config(4, flags=flags))
    mod = live.kernel.spawn_module(
        kind="program",
        n_points=4,
        field=live.output_module.field,
        origin=live.output_module.origin,
        name="Prog-delay",
        program=program,
    )
    incoming = []
    ctx = ActivationContext(tick=0, dt=1, allowed_destinations=())
    mod.activate(incoming, ctx)
    assert mod.delay_remaining == 2
    assert mod.pc == 1
    ckpt = tmp_path / "prog.pt"
    live.checkpoint(ckpt)
    restored = Organism(tiny_config(4, flags=flags))
    restored.restore(ckpt)
    other = restored.kernel.registry.require("Prog-delay")
    assert other.delay_remaining == 2
    assert other.pc == 1
    assert other.call_stack == []
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    other.activate(incoming, ctx)
    assert other.delay_remaining == 1


def test_compose_wrapper_emits_to_first_member():
    org = _wb_org(
        workbench_create=True,
        workbench_connect=True,
        workbench_compose=True,
    )
    a = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    b = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    composed = org.kernel.submit_workbench(Instruction(Opcode.COMPOSE, (a.created_id, b.created_id)))
    assert composed.ok, composed.detail
    wrapper = org.kernel.registry.get(composed.created_id)
    assert wrapper.instructions
    assert wrapper.instructions[0].opcode is Opcode.EMIT
    first = org.kernel.registry.get(a.created_id)
    ctx = ActivationContext(tick=0, dt=1, allowed_destinations=((first.id, "interface"),))
    from kernel.signal import Signal

    def ping(value: float, sig_id: int):
        payload = torch.ones(8) * value
        return wrapper.activate(
            [
                Signal(
                    id=sig_id,
                    source_module=0,
                    source_socket="interface",
                    destination_module=wrapper.id,
                    destination_socket="interface",
                    payload=payload,
                    timestamp=0,
                    causal_activation_id=None,
                )
            ],
            ctx,
        )

    reqs1 = ping(0.5, 1)
    reqs2 = ping(-0.25, 2)
    assert reqs1 and reqs2
    assert reqs1[0].destination_module == first.id
    assert reqs2[0].destination_module == first.id
    assert float(reqs1[0].payload[0]) == pytest.approx(0.5)
    assert float(reqs2[0].payload[0]) == pytest.approx(-0.25)
    assert wrapper.pc == 0


def test_create_rejects_oversized_n_without_allocating():
    import kernel.kernel as kmod

    calls: list[int] = []
    orig = kmod.NeuralSphere.__init__

    def guarded(self, *args, **kwargs):
        n = args[2] if len(args) > 2 else kwargs.get("n_points")
        calls.append(int(n))
        if int(n) > 10_000:
            raise AssertionError(f"must not allocate n_points={n}")
        return orig(self, *args, **kwargs)

    kmod.NeuralSphere.__init__ = guarded
    try:
        org = _wb_org(workbench_create=True, workbench_resize=True)
        seed_n = len(calls)
        for n in (100_000, 2_000_000_000):
            result = org.kernel.submit_workbench(
                Instruction(Opcode.CREATE, (TYPE_SPHERE, n, FIELD_MIDDLE))
            )
            assert result.ok is False, result.detail
            assert "max_module_points" in result.detail
        assert len(calls) == seed_n
        made = org.kernel.submit_workbench(
            Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))
        )
        assert made.ok, made.detail
        resized = org.kernel.submit_workbench(
            Instruction(Opcode.RESIZE, (made.created_id, 100_000))
        )
        assert resized.ok is False
        assert "max_module_points" in resized.detail
    finally:
        kmod.NeuralSphere.__init__ = orig


def test_sixty_five_instructions_are_rejected_not_truncated():
    from substrate.binary_vm import MAX_BLOB_BYTES, MAX_INSTRUCTIONS

    org = _wb_org(workbench_create=True)
    blob = bytes((int(Opcode.INSPECT), 0)) * (MAX_INSTRUCTIONS + 1)
    assert len(blob) < MAX_BLOB_BYTES
    before = len(org.kernel.traces.of_kind("workbench"))
    n_modules = len(org.kernel.registry)
    results = org.kernel.workbench.execute_blob(blob)
    assert results
    assert results[0].ok is False
    assert results[0].op == "DECODE"
    assert "limit" in results[0].detail.lower()
    after = org.kernel.traces.of_kind("workbench")
    new = after[before:]
    assert new
    assert all(event.data.get("ok") is False for event in new)
    assert all(event.data.get("op") == "DECODE" for event in new)
    assert not any(event.data.get("ok") is True for event in new)
    assert len(org.kernel.registry) == n_modules


def test_oversized_blob_is_rejected():
    from substrate.binary_vm import MAX_BLOB_BYTES

    org = _wb_org(workbench_create=True)
    blob = b"\x0a\x00" * (MAX_BLOB_BYTES + 8)
    results = org.kernel.workbench.execute_blob(blob)
    assert results
    assert results[0].ok is False
    assert "MAX_BLOB" in results[0].detail or "blob" in results[0].detail.lower()


def test_halt_restarts_procedure_delay_keeps_pc():
    halt_prog = encode_program(
        [
            Instruction(Opcode.EMIT, (0, 0, 4)),
            Instruction(Opcode.HALT, ()),
        ]
    )
    delay_prog = encode_program(
        [
            Instruction(Opcode.DELAY, (3,)),
            Instruction(Opcode.HALT, ()),
        ]
    )
    halt = ProgramModule(
        1, "H", 4, halt_prog, device=torch.device("cpu"), dtype=torch.float32
    )
    delay = ProgramModule(
        2, "D", 4, delay_prog, device=torch.device("cpu"), dtype=torch.float32
    )
    ctx = ActivationContext(tick=0, dt=1, allowed_destinations=((9, "interface"),))
    from kernel.signal import Signal

    sig = Signal(
        id=1,
        source_module=0,
        source_socket="interface",
        destination_module=1,
        destination_socket="interface",
        payload=torch.ones(4),
        timestamp=0,
        causal_activation_id=None,
    )
    halt.activate([sig], ctx)
    assert halt.pc == 0
    delay.activate([sig], ctx)
    assert delay.delay_remaining == 3
    assert delay.pc == 1


def test_v2_005_enables_construction_ops_only_on_w_arm():
    from main import config_from_protocol, load_protocol

    w = config_from_protocol(load_protocol(Path("experiments") / "v2-005-W.yaml"))
    f = config_from_protocol(load_protocol(Path("experiments") / "v2-005-F.yaml"))
    assert w.flags.workbench_create is True
    assert w.flags.workbench_connect is True
    assert w.flags.workbench_clone is True
    assert w.flags.workbench_retire is True
    assert w.flags.workbench_compose is False
    assert w.plasticity.lr_pred == 0.001
    assert w.plasticity.lr_r == 0.0
    assert f.flags.workbench_active is False


def test_strict_decode_still_roundtrips():
    program = [
        Instruction(Opcode.CREATE, (0, 200, 1)),
        Instruction(Opcode.HALT, ()),
    ]
    blob = encode_program(program)
    back = decode_program(blob, strict=True)
    assert [i.opcode for i in back] == [i.opcode for i in program]
