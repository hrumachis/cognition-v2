"""Small binary instruction language.

Two layers share the same encoding:

A. Structural Workbench instructions (CREATE, CONNECT, ...).
B. Program-module computational instructions (READ, ADD, EMIT, ...).

The language is small, compositional, executable, and learnable. The
organism is not given Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Sequence, Tuple


class Opcode(IntEnum):
    # --- A. Structural Workbench ---
    CREATE = 0x01
    CONNECT = 0x02
    DISCONNECT = 0x03
    CLONE = 0x04
    RESIZE = 0x05
    COMPOSE = 0x06
    RETIRE = 0x07
    FREEZE = 0x08
    UNFREEZE = 0x09
    INSPECT = 0x0A

    # --- B. Program computational ---
    READ = 0x10
    WRITE = 0x11
    ACCUMULATE = 0x12
    ADD = 0x13
    MULTIPLY = 0x14
    COMPARE = 0x15
    GATE = 0x16
    BRANCH = 0x17
    DELAY = 0x18
    EMIT = 0x19
    CALL = 0x1A
    RETURN = 0x1B
    HALT = 0x1F


STRUCTURAL_OPS = frozenset(
    {
        Opcode.CREATE,
        Opcode.CONNECT,
        Opcode.DISCONNECT,
        Opcode.CLONE,
        Opcode.RESIZE,
        Opcode.COMPOSE,
        Opcode.RETIRE,
        Opcode.FREEZE,
        Opcode.UNFREEZE,
        Opcode.INSPECT,
    }
)

# CREATE type / field encodings
TYPE_SPHERE = 0
TYPE_PROGRAM = 1
FIELD_CORE = 0
FIELD_MIDDLE = 1
FIELD_OUTER = 2


@dataclass(frozen=True)
class Instruction:
    opcode: Opcode
    args: Tuple[int, ...] = ()

    def encode(self) -> bytes:
        if len(self.args) > 255:
            raise ValueError("too many operands")
        out = bytearray()
        out.append(int(self.opcode) & 0xFF)
        out.append(len(self.args) & 0xFF)
        for arg in self.args:
            # uint32 little-endian; signed values are stored two's complement
            out.extend((int(arg) & 0xFFFFFFFF).to_bytes(4, "little", signed=False))
        return bytes(out)


def encode_program(instructions: Sequence[Instruction]) -> bytes:
    return b"".join(inst.encode() for inst in instructions)


MAX_ARGS = 32
MAX_BLOB_BYTES = 4096
MAX_INSTRUCTIONS = 64


def decode_program(blob: bytes, *, strict: bool = False) -> List[Instruction]:
    """Decode a Workbench/program blob.

    strict=True raises on truncated or unknown bytes (tests, known-good
    programs). strict=False stops at the first undecodable boundary so
    arbitrary neural-quantized blobs cannot crash the kernel.
    Exceeding MAX_INSTRUCTIONS always raises so a 65-instruction blob
    is rejected rather than silently truncated.
    """
    instructions: List[Instruction] = []
    i = 0
    n = len(blob)
    while i < n:
        if i + 2 > n:
            if strict:
                raise ValueError("truncated instruction header")
            break
        try:
            op = Opcode(blob[i])
        except ValueError:
            if strict:
                raise ValueError(f"unknown opcode {blob[i]:#04x}") from None
            break
        argc = blob[i + 1]
        if argc > MAX_ARGS:
            if strict:
                raise ValueError(f"argc {argc} exceeds {MAX_ARGS}")
            break
        i += 2
        args: List[int] = []
        truncated = False
        for _ in range(argc):
            if i + 4 > n:
                truncated = True
                break
            raw = int.from_bytes(blob[i : i + 4], "little", signed=False)
            # interpret as signed int32
            if raw >= 0x80000000:
                raw -= 0x100000000
            args.append(raw)
            i += 4
        if truncated:
            if strict:
                raise ValueError("truncated operand")
            break
        instructions.append(Instruction(op, tuple(args)))
        if len(instructions) >= MAX_INSTRUCTIONS and i < n:
            raise ValueError(f"instruction limit exceeded ({MAX_INSTRUCTIONS})")
    return instructions


def payload_to_blob(payload) -> bytes:
    """Map a module payload to Workbench bytes.

    Neural interface values live in [-1, 1]; those are affine-mapped to
    uint8. Payloads that are already nearly-integral in [0, 255] (program
    memory) pass through as raw bytes.
    """
    import torch

    flat = payload.detach().flatten().to("cpu", torch.float32)
    if flat.numel() == 0:
        return b""
    integral = (flat - flat.round()).abs().max().item() < 1e-3
    in_byte = bool((flat >= -0.5).all() and (flat <= 255.5).all())
    if integral and in_byte:
        return bytes(int(v) & 0xFF for v in flat.round().tolist())
    x = torch.clamp(flat, -1.0, 1.0)
    u = torch.round((x + 1.0) * 127.5).to(torch.int64).clamp(0, 255)
    return bytes(int(v) for v in u.tolist())


def encode_weight(weight: float) -> int:
    """Quantize w ∈ [-1, 1] to signed int16 range stored in an int32 operand."""
    w = max(-1.0, min(1.0, float(weight)))
    return int(round(w * 32767.0))


def decode_weight(q: int) -> float:
    return max(-1.0, min(1.0, q / 32767.0))
