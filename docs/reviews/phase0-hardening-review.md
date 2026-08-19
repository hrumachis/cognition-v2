Four things I would fix now
1. Causal provenance is currently forgeable

This is a real invariant violation.

EmissionRequest says the kernel owns causal provenance, but it contains:

causal_parent: Optional[int]

and Kernel.stamp() copies whatever the module supplies.

So a module cannot fake:

source_module
timestamp
signal id

but it can fake who caused the signal.

Remove causal information from EmissionRequest.

I would actually upgrade the model from one parent to:

Activation {
    activation_id
    incoming_signal_ids[]
}

Then every emitted signal contains:

causal_activation_id

stamped by the kernel.

This handles the important case where an activation was caused by five incoming signals rather than arbitrarily pretending only incoming[0] mattered.

2. Nondeterministic wall-clock CPU time is being injected into the organism

This is the biggest correctness problem I found.

Every activation is timed using:

time.perf_counter()

and accumulated into cpu_seconds.

Then ResourceSnapshot.as_vector() includes cpu_seconds.

And every 8 ticks in the normal configuration, that resource vector gets injected into Meta-0.

Therefore:

same seed
same signals
same machine

can still produce:

slightly different CPU timing
ΓåÆ slightly different Meta-0 input
ΓåÆ different Meta-0 state

That violates our deterministic experimental substrate.

The current determinism tests hide this because tiny_config() sets:

telemetry_period=10_000

so telemetry doesn't fire during those tests.

Split resources into:

DETERMINISTIC INTERNAL TELEMETRY
tick
signal_count
queue_depth
module_count
parameter_count
connection_count
structural_ops
logical latency

and:

EXTERNAL DIAGNOSTICS ONLY
wall CPU seconds
wall latency
OS memory
machine load

Never feed wall-clock measurements into the organism during reproducible experiments.

3. External socket permissions need direction

Right now grant() effectively gives a module both access and subscription to an external socket.

But these should have fundamentally different permissions:

env.input          READ only
env.output         WRITE only


kernel.telemetry   READ only
kernel.resources   READ only
kernel.timing      READ only


kernel.workbench   WRITE only

This matters for the immutable physics.

I'd represent permissions as:

READ
WRITE

or:

SUBSCRIBE
EMIT

separately.

Also, inject_external(..., destination=id) currently allows a kernel caller to explicitly target a module without checking that the destination is subscribed to that external socket.

Make external delivery enforce:

can_receive_external(destination, socket)

even when a destination is explicitly supplied.

Then the socket boundary becomes real rather than conventional.

4. The determinism fingerprint is too weak

Current trace fingerprint uses essentially:

tick
kind
source
destination
payload_sum

Two completely different vectors can have identical sums:

[1,0,ΓêÆ1]

and:

[0,0,0].

So the test could declare two trajectories identical even when their actual neural states differ.

Instead compute a canonical cryptographic hash over:

signal metadata
full payload bytes
activation state hashes
structural events
connection state

And the strongest test should compare entire organism state, not merely trace summaries.

Something like:

run v2-001 twice
same seed
same environment
192 microticks
        Γåô
state_hash(A) == state_hash(B)
trace_hash(A) == trace_hash(B)

That should be a Phase-0 gate.

There is one important mismatch with your sphere design

Right now an inter-sphere Connection has one scalar weight:

weight: float

for the whole sphere-to-sphere relationship.

But the architecture you described was more interesting:

A point 0 ΓöÇΓöÇw0ΓöÇΓöÇ B point 0
A point 1 ΓöÇΓöÇw1ΓöÇΓöÇ B point 1
A point 2 ΓöÇΓöÇw2ΓöÇΓöÇ B point 2
...

and for a 1ΓåÆ5 harmonic projection:

A0
 Γö£ΓöÇw0ΓåÆ B0
 Γö£ΓöÇw1ΓåÆ B1
 Γö£ΓöÇw2ΓåÆ B2
 Γö£ΓöÇw3ΓåÆ B3
 ΓööΓöÇw4ΓåÆ B4

Those connector weights are themselves part of the learned relationship between spheres.

I think you were right about this.

Change:

weight: float

to something conceptually like:

weights: Tensor[max(source_n, dest_n)]

with one signed weight per physical harmonic line.

For equal sizes:

y
i
	ΓÇï

=w
i
	ΓÇï

x
i
	ΓÇï

.

For 1ΓåÆk fan:

y
ik+j
	ΓÇï

=w
ik+j
	ΓÇï

x
i
	ΓÇï

.

For kΓåÆ1:

y
i
	ΓÇï

=
k
1
	ΓÇï

j
Γêæ
	ΓÇï

w
ik+j
	ΓÇï

x
ik+j
	ΓÇï

.

Initialize all branch weights from the current scalar initial value.

Phase 0 keeps them frozen.

Later they become learnable.

That gives the inter-sphere topology much more expressive power.

One other sphere design decision I would reconsider

W_h is deliberately made symmetric:

0.5 * (drawn + drawn.T)

so eigvalsh() can cheaply/stably scale its spectrum.

That's mathematically convenient, but it imposes a significant constraint on sphere dynamics.

For the kind of:

multidimensional realtime dynamical cognition

we're trying to investigate, I'd prefer non-symmetric recurrent dynamics.

Non-symmetric recurrent matrices can support richer rotations, transients, cycles and non-normal dynamics.

A good initialization could be:

random non-symmetric
        Γåô
estimate operator/spectral scale
        Γåô
scale near desired radius

using a few power iterations rather than a full eigendecomposition.

I wouldn't necessarily change this before mechanical Phase 0, but I would change/test it before Phase 1 becomes a scientific learning experiment.

Output/routing also needs one conceptual correction

Currently when learned_routing=True, every NeuralSphere becomes a router, and routing decisions are taken directly from the first coordinates of H:

scores = module.H[:len(edges)]
score > 0 ΓåÆ use edge

I wouldn't keep that.

It permanently assigns semantic meaning:

ΓÇ£first state dimensions = routing control.ΓÇ¥

And if the module gains/removes connections, the meaning of those dimensions changes.

Use a learned routing head instead:

r=W
route
	ΓÇï

H+b
route
	ΓÇï

.

Initially grant that facility only to the bootstrap Output sphere.

Later the Workbench can create/enable routing capability on other modules.

Then routing can become distributed rather than us declaring that every sphere is always a router.

That matches your concept better.

The Workbench has an important future issue

The binary ISA itself is good.

But a NeuralSphere emits values constrained to approximately:

[ΓêÆ1,1].

The Workbench path currently converts those floats directly to integers/bytes.

Therefore a sphere can naturally produce almost only:

-1
0
1

after integer conversion.

It cannot realistically construct an arbitrary bytecode stream containing:

0x07
0x19
200
500
module IDs
32-bit operands
...

So before Phase 4 we need a neural ΓåÆ discrete assembly bridge.

For example, a Workbench request head could output:

opcode logits
operand-0 distribution
operand-1 distribution
operand-2 distribution

and the immutable bridge discretizes those into an instruction.

That is much cleaner than pretending continuous neural activations are already bytes.

Also, malformed decode_program() input can currently throw before Workbench.execute()'s error handling gets control. So arbitrary model-generated Workbench bytes could crash that pathway. Fix that before enabling the Workbench socket.

Not a Phase-0 blocker because those capabilities are disabled.

ProgramModule is good to have, but it's clearly future code

I like that it exists behind the feature flag.

But before enabling it:

checkpoint pc
checkpoint call_stack
checkpoint delay_remaining
let EMIT actually select a destination rather than always using allowed_destinations[0]
revise COMPOSE

Currently persistence only stores tensors and program bytes; those execution-control fields aren't persisted.

And current COMPOSE constructs an empty ProgramModule, connects it to the first member, then mutates the existing member chain. The empty wrapper itself can't execute anything.

So don't use COMPOSE scientifically yet.

One experiment-harness issue

You learned this lesson in v1 already: experiment results need to be visible from GitHub.

Current .gitignore ignores:

experiments/runs/*

completely.

That means when you tell me:

ΓÇ£I ran v2-001, check resultsΓÇ¥

I won't see them.

I'd use:

experiments/runs/<run-id>/
    manifest.json          TRACKED
    protocol.yaml          TRACKED
    report.json            TRACKED
    metrics.csv            TRACKED
    trace_summary.json     TRACKED


    live/
        checkpoint.pt      IGNORED
        full_trace.*       IGNORED if huge

Manifest should record:

source_hash
protocol_hash
seed
PyTorch version
device
dtype
start/end state hashes

Then run ΓåÆ commit ΓåÆ push ΓåÆ I can inspect everything.

Do that before the first real experiment.

And I found one Phase-1 environment bug

SignalPredictionEnv.reset() returns pattern 0 but leaves t=0.

Then the next observe() also returns pattern 0 before incrementing the counter.

So the sequence starts approximately:

pattern0
pattern0
pattern1
pattern2
...

Also receive() claims it's evaluating the next pattern, but immediately after reset it targets pattern 0.

Fix the temporal contract before using prediction MSE as a scientific metric.

Additionally, receive() returns prediction_mismatch events, but main.py currently discards those returned EnvEvents rather than turning them into external signals.

That's okay for external measurement, but if later you intend the organism to observe consequences, we need an explicit environmental-event socket.

What I would do next

Do not add intelligence features yet.

Make one commit called something like:

harden Phase-0 substrate invariants

Scope it to:

kernel-owned causal provenance;
deterministic vs nondeterministic telemetry separation;
directional external-socket capabilities;
stronger trace/state hashing;
per-harmonic-line connector weights;
experiment result/provenance layout.

Then run:

pytest -q
python main.py validate
python main.py run experiments/v2-001.yaml

I would also add a full-size twin test using the actual v2-001 config, not only tiny_config:

organism A seed=42
organism B seed=42


same 32 external observations
same 192 inner microticks


assert complete_state_hash(A) == complete_state_hash(B)
assert complete_trace_hash(A) == complete_trace_hash(B)

Once that passes, Phase 0 is genuinely finished.

Then we freeze the substrate and start Phase 1: local adaptation.

My overall assessment

I would keep roughly 85ΓÇô90% of what is here.

The architecture is not drifting back toward a conventional ΓÇ£AI model with named faculties.ΓÇ¥ It really is becoming a signal-driven modular neural organism with protected physics and later self-construction, which is the correct direction for this project.

The next work is less exciting but more important: make the physics completely trustworthy before asking what sort of cognition appears inside it.
