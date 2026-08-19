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
Topology A allows. `HALT` ends the activation and restarts at
instruction 0 next time, so the wrapper is reusable. `DELAY` keeps its
continuation PC.

## Allocation bounds

`max_module_points` (default 1000) is checked before CREATE/RESIZE
allocation. Blobs larger than `MAX_BLOB_BYTES` (4096) or more than
`MAX_INSTRUCTIONS` (64) are rejected as a unit.

Oversized instruction streams are rejected as a unit: a 65-instruction
blob fails DECODE and executes nothing, rather than running the first 64.

Phase 4 may enable `CREATE CONNECT CLONE RETIRE`
(`docs/PHASE4_CONSTRUCTION.md`). Compose/resize stay off.

## Workbench result facts (Phase 4A)

`kernel.workbench.result` is subscribe-only. The kernel does not throw
away `WorkbenchResult`. After `execute_blob`, the requester receives an
8-d fact on the next logical tick:

| index | fact |
| --- | --- |
| 0 | decode_valid |
| 1 | recognized opcode / 32 |
| 2 | execution_ok |
| 3 | failure_stage / 4 (none, decode, unrecognized, permission, execution) |
| 4 | created_module_id / 64 |
| 5 | connection_id / 64 |
| 6 | module_delta |
| 7 | connection_delta |

These are facts about what occurred. There is no reward, utility, good,
or bad field. Delivery crop/pads like any other external signal.

Output is subscribed. Direct `submit_workbench` from the test harness
does not synthesize a fact; only socket submissions do.