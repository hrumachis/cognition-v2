"""Program modules execute Workbench-approved binary programs.

Neural spheres approximate; program modules hold explicit procedures.
The organism may later choose which form a reusable computation should
take. Isolation still holds: a program cannot address another module's
memory, only emit signals the kernel will stamp.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from kernel.permissions import Field, Origin
from kernel.signal import EmissionRequest, Signal, payload_is_safe
from substrate.binary_vm import Opcode, Instruction, decode_program
from substrate.module import ActivationContext, Module


class ProgramModule(Module):
    def __init__(
        self,
        module_id: int,
        name: str,
        n_points: int,
        program: bytes,
        *,
        field: Field = Field.PROGRAM,
        origin: Origin = Origin.SELF_CREATED,
        device: torch.device,
        dtype: torch.dtype,
        max_steps: int = 256,
        memory_size: int | None = None,
    ) -> None:
        super().__init__(
            module_id,
            name,
            n_points,
            field=field,
            origin=origin,
            protected=False,
            device=device,
            dtype=dtype,
        )
        self.program = bytes(program)
        self.instructions: List[Instruction] = decode_program(self.program, strict=False)
        self.max_steps = max_steps
        mem_n = memory_size or max(n_points, 16)
        self.memory = torch.zeros(mem_n, device=device, dtype=dtype)
        self.registers = torch.zeros(16, device=device, dtype=dtype)
        self.pc = 0
        self.call_stack: List[int] = []
        self.delay_remaining = 0

    def load_program(self, program: bytes) -> None:
        self.program = bytes(program)
        self.instructions = decode_program(self.program, strict=False)
        self.pc = 0
        self.call_stack.clear()
        self.delay_remaining = 0

    def reset_state(self) -> None:
        super().reset_state()
        self.memory.zero_()
        self.registers.zero_()
        self.pc = 0
        self.call_stack.clear()
        self.delay_remaining = 0

    def activate(
        self, incoming: Sequence[Signal], ctx: ActivationContext
    ) -> List[EmissionRequest]:
        for sig in incoming:
            n = min(sig.payload.numel(), self.memory.numel(), self.n_points)
            self.memory[:n] = sig.payload[:n]
            self.H[:n] = sig.payload[:n]
        if self.delay_remaining > 0:
            self.delay_remaining -= 1
            return []
        return self._run(ctx)

    def _run(self, ctx: ActivationContext) -> List[EmissionRequest]:
        emitted: List[EmissionRequest] = []
        steps = 0
        n_inst = len(self.instructions)
        if n_inst == 0:
            return emitted
        while steps < self.max_steps and 0 <= self.pc < n_inst:
            inst = self.instructions[self.pc]
            self.pc += 1
            steps += 1
            op = inst.opcode
            a = inst.args

            if op is Opcode.HALT:
                # Event-driven: stop this activation; restart at 0 next time.
                self.pc = 0
                break
            elif op is Opcode.READ:
                addr, reg = int(a[0]), int(a[1])
                self.registers[reg] = self.memory[addr % self.memory.numel()]
            elif op is Opcode.WRITE:
                reg, addr = int(a[0]), int(a[1])
                self.memory[addr % self.memory.numel()] = self.registers[reg]
            elif op is Opcode.ACCUMULATE:
                r1, r2 = int(a[0]), int(a[1])
                self.registers[r1] = self.registers[r1] + self.registers[r2]
            elif op is Opcode.ADD:
                self.registers[int(a[2])] = self.registers[int(a[0])] + self.registers[int(a[1])]
            elif op is Opcode.MULTIPLY:
                self.registers[int(a[2])] = self.registers[int(a[0])] * self.registers[int(a[1])]
            elif op is Opcode.COMPARE:
                left = float(self.registers[int(a[0])].item())
                right = float(self.registers[int(a[1])].item())
                if left > right:
                    self.registers[int(a[2])] = 1.0
                elif left < right:
                    self.registers[int(a[2])] = -1.0
                else:
                    self.registers[int(a[2])] = 0.0
            elif op is Opcode.GATE:
                cond, val, dest = int(a[0]), int(a[1]), int(a[2])
                self.registers[dest] = (
                    self.registers[val]
                    if float(self.registers[cond].item()) > 0
                    else torch.zeros((), device=self.device, dtype=self.dtype)
                )
            elif op is Opcode.BRANCH:
                reg, offset = int(a[0]), int(a[1])
                if float(self.registers[reg].item()) > 0:
                    self.pc = self.pc + offset
            elif op is Opcode.DELAY:
                self.delay_remaining = max(0, int(a[0]))
                break
            elif op is Opcode.EMIT:
                sock_unused, start, count = int(a[0]), int(a[1]), int(a[2])
                start = max(0, start)
                count = max(1, min(count, self.n_points, self.memory.numel() - start))
                payload = self.memory[start : start + count].detach().clone()
                if payload.numel() < self.n_points:
                    padded = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
                    padded[: payload.numel()] = payload
                    payload = padded
                if payload_is_safe(payload):
                    dests = ctx.allowed_destinations
                    if dests:
                        dest_id, dest_socket = dests[0]
                        emitted.append(
                            EmissionRequest(
                                source_socket="interface",
                                destination_module=dest_id,
                                destination_socket=dest_socket,
                                payload=payload,
                                delay=1,
                            )
                        )
                del sock_unused
            elif op is Opcode.CALL:
                self.call_stack.append(self.pc)
                self.pc = int(a[0])
            elif op is Opcode.RETURN:
                if not self.call_stack:
                    break
                self.pc = self.call_stack.pop()
            else:
                # Structural opcodes are meaningless inside a program module.
                break
        if self.delay_remaining == 0 and (self.pc < 0 or self.pc >= n_inst):
            self.pc = 0
        self.H = self.memory[: self.n_points].detach().clone()
        return emitted

    def parameters(self) -> Dict[str, torch.Tensor]:
        blob = list(self.program)
        return {
            "_program_u8": torch.tensor(blob, dtype=torch.int64)
            if blob
            else torch.zeros(0, dtype=torch.int64)
        }

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        tensors = super().state_tensors()
        tensors["memory"] = self.memory
        tensors["registers"] = self.registers
        tensors["_pc"] = torch.tensor([self.pc], dtype=torch.int64)
        tensors["_delay_remaining"] = torch.tensor([self.delay_remaining], dtype=torch.int64)
        tensors["_call_stack"] = torch.tensor(self.call_stack, dtype=torch.int64)
        return tensors

    def load_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        packed = dict(tensors)
        prog = packed.pop("_program_u8", None)
        pc = packed.pop("_pc", None)
        delay = packed.pop("_delay_remaining", None)
        stack = packed.pop("_call_stack", None)
        super().load_tensors(packed)
        if prog is not None and prog.numel() > 0:
            self.program = bytes(int(x) & 0xFF for x in prog.detach().cpu().flatten().tolist())
            self.instructions = decode_program(self.program, strict=False)
        if pc is not None:
            self.pc = int(pc.detach().cpu().reshape(-1)[0].item())
        if delay is not None:
            self.delay_remaining = int(delay.detach().cpu().reshape(-1)[0].item())
        if stack is not None and stack.numel() > 0:
            self.call_stack = [int(x) for x in stack.detach().cpu().flatten().tolist()]
        elif stack is not None:
            self.call_stack = []
