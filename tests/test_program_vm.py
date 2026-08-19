from __future__ import annotations

import torch

from kernel.signal import Signal
from substrate.binary_vm import (
    Instruction,
    Opcode,
    decode_program,
    decode_weight,
    encode_program,
    encode_weight,
)
from substrate.module import ActivationContext
from substrate.program_module import ProgramModule


def test_encode_decode_roundtrip():
    program = [
        Instruction(Opcode.CREATE, (0, 200, 1)),
        Instruction(Opcode.CONNECT, (3, 4, encode_weight(-0.5))),
        Instruction(Opcode.ADD, (0, 1, 2)),
        Instruction(Opcode.HALT, ()),
    ]
    blob = encode_program(program)
    back = decode_program(blob)
    assert [i.opcode for i in back] == [i.opcode for i in program]
    assert back[0].args == (0, 200, 1)
    assert abs(decode_weight(back[1].args[2]) - (-0.5)) < 1e-4


def test_program_adds_and_emits():
    program = encode_program(
        [
            Instruction(Opcode.READ, (0, 0)),
            Instruction(Opcode.READ, (1, 1)),
            Instruction(Opcode.ADD, (0, 1, 2)),
            Instruction(Opcode.WRITE, (2, 2)),
            Instruction(Opcode.EMIT, (0, 0, 4)),
            Instruction(Opcode.HALT, ()),
        ]
    )
    device = torch.device("cpu")
    dtype = torch.float32
    mod = ProgramModule(
        1, "P", 4, program, device=device, dtype=dtype, memory_size=8
    )
    incoming = [
        Signal(
            id=1,
            source_module=0,
            source_socket="interface",
            destination_module=1,
            destination_socket="interface",
            payload=torch.tensor([2.0, 3.0, 0.0, 0.0]),
            timestamp=0,
            causal_activation_id=None,
        )
    ]
    ctx = ActivationContext(tick=0, dt=1, allowed_destinations=((9, "interface"),))
    reqs = mod.activate(incoming, ctx)
    assert len(reqs) == 1
    assert reqs[0].destination_module == 9
    assert abs(float(mod.memory[2].item()) - 5.0) < 1e-5


def test_branch_and_compare():
    # r0 = mem[0]; r1 = mem[1]; compare r0 r1 r2; branch if r2>0 over HALT to ADD
    program = encode_program(
        [
            Instruction(Opcode.READ, (0, 0)),
            Instruction(Opcode.READ, (1, 1)),
            Instruction(Opcode.COMPARE, (0, 1, 2)),
            Instruction(Opcode.BRANCH, (2, 1)),  # skip HALT if r0 > r1
            Instruction(Opcode.HALT, ()),
            Instruction(Opcode.ADD, (0, 1, 3)),
            Instruction(Opcode.WRITE, (3, 2)),
            Instruction(Opcode.HALT, ()),
        ]
    )
    mod = ProgramModule(
        1, "P", 4, program, device=torch.device("cpu"), dtype=torch.float32
    )
    incoming = [
        Signal(
            id=1,
            source_module=0,
            source_socket="x",
            destination_module=1,
            destination_socket="interface",
            payload=torch.tensor([4.0, 1.0, 0.0, 0.0]),
            timestamp=0,
            causal_activation_id=None,
        )
    ]
    ctx = ActivationContext(tick=0, dt=1, allowed_destinations=())
    mod.activate(incoming, ctx)
    assert abs(float(mod.memory[2].item()) - 5.0) < 1e-5
