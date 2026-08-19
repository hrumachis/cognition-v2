# Workbench hardening (pre–Phase 4)

Phase 3 is frozen negative. Phase 4 asks whether the organism can
improve by editing its graph. That stays disabled until this path is
mechanically safe. The organism still cannot modify the Workbench
implementation.

## Neural → binary

Neural payloads live in \([-1,1]\). `payload_to_blob` affine-maps those
to uint8. Payloads that are already nearly-integral in \([0,255]\) (program
memory) pass through. Output no longer has to emit integer 0–255 values
to be heard.

## Safe decode

`decode_program(..., strict=False)` stops at truncated headers, unknown
opcodes, oversized argc, or truncated operands. `execute_blob` never
raises into the scheduler; malformed blobs become a failed
`WorkbenchResult`.

## Routable ops

`kernel.workbench` is an Output destination whenever *any* structural
Workbench flag is on (`workbench_create|connect|clone|retire|resize|compose`),
not only create/connect. Each opcode is still feature-checked.

## Duplicate edges

`Kernel.connect` refuses a second edge with the same
`(source, dest, source_socket, dest_socket)`. Connections remain uniquely
identified by id.

## Program control state

`ProgramModule` checkpoints and hashes `pc`, `call_stack`,
`delay_remaining`, memory, registers, and the program bytes.

## COMPOSE

COMPOSE installs a program that copies incoming activation into memory
and `EMIT`s to the first member, then chains remaining members when
Topology A allows. It is a pipeline, not an empty wrapper.

Self-construction flags stay off in v2-001 through v2-004.