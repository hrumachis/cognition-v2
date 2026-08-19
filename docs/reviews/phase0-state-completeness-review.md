I found three final Phase-0 issues
1. Checkpointing still misses deterministic telemetry state

latency_ticks depends on:

last_input_tick
last_output_tick

inside ResourceMeter.

But checkpoint state currently saves only:

resource_signal_count
resource_dropped
resource_structural

—not last_input_tick or last_output_tick.

And restore likewise does not restore them.

So this can happen:

continuous organism
    latency_ticks = 5


checkpoint → restore
    latency_ticks = 0

Then the next telemetry signal differs.

That violates:

checkpointed continuation=continuous continuation.

Add:

resource_last_input_tick: int
resource_last_output_tick: int

to OrganismState, save them, restore them.

Then add a persistence test with:

telemetry_period=2

so telemetry is actually active across the checkpoint boundary.

2. complete_state_hash() still isn't truly complete

It now hashes neural tensors, connection weights and queued signals, which is a big improvement.

But it does not hash several pieces of state that can alter future behavior:

resource signal_count
dropped_signals
structural_ops
last_input_tick
last_output_tick


external socket subscriptions
external emit permissions


module:
    field
    origin
    protected
    anchor
    frozen


connection:
    topology
    source_socket
    dest_socket
    weights_learnable


registry next module id
next connection id


feature flags

Two organisms could therefore have:

same complete_state_hash

but behave differently after the next signal.

The definition we want is:

H(S
1
	​

)=H(S
2
	​

)⇒same future evolution under same future inputs
	​


as far as deterministic state is concerned.

So hash all future-causal deterministic state.

Do not hash:

cpu_seconds
wall-clock timestamps
OS memory

because those are diagnostics only.

3. Source provenance is captured at the end, not the beginning

write_run() currently does:

"source_hash": source_hash()

when results are written after the experiment.

For v2-001 this is harmless because it runs quickly.

But later imagine a six-hour experiment:

10:00 run starts using source A
13:00 someone edits sphere.py
16:00 run ends

The manifest would hash source B even though most/all execution used source A.

Freeze this at startup:

run_source_hash = source_hash()
run_protocol_hash = protocol_hash(spec)

before creating the organism.

Then pass those frozen values into write_run().

Same principle we eventually reached in Cognition v1.

One important Phase-1 blocker

After those three fixes, Phase 0 can be frozen.

But do not run v2-002 scientifically yet.

There is currently a problem with the thing called “next-signal prediction.”

Kernel initializes:

self._pending_actuals = {}

and during plasticity does:

actual = self._pending_actuals.pop(
    module.id,
    incoming[0].payload
)

I found no path that actually fills _pending_actuals.

Therefore the default actual_next is the current incoming signal, not the next signal.

So the plasticity rule is effectively learning something closer to:

H
t−1
	​

→X
t
	​


depending on the activation sequence, rather than the explicitly intended temporal target being managed correctly.

Before Phase 1, define the temporal plasticity contract carefully.

For each module:

activation t
    state H_t
    produce prediction P_t
    store prediction context
        ↓
next relevant activation t+1
    receive X_{t+1}
    now update P_t against X_{t+1}

In other words:

P
t
	​

=f(H
t
	​

)

then only later:

e
t+1
	​

=P
t
	​

−X
t+1
	​

.

Don't call something actual_next unless it is genuinely temporally next.

This matters enormously because Phase 1's research question is specifically:

Can local dynamics become predictive without a global reward?

The target timing has to be exact.

One repo cleanup

The latest commit ec4b43b... added an older pre-hardening v2-001-20260819T062536Z/report.json plus a huge fix.md containing my previous review text.

You now have two v2-001 directories:

062536Z — old/pre-hardening
065354Z — hardened run

I'd either delete the old run or rename/archive it clearly:

experiments/archive/pre-hardening-v2-001-...

And move/delete fix.md; otherwise future reviews may mistake old complaints for current architecture.

A better place if you want to retain it:

docs/reviews/phase0-hardening-review.md
My current verdict

Architecturally:

good
	​


Phase-0 physics:

almost ready
	​


I would make one final small commit:

complete deterministic Phase-0 state

containing only:

persist last_input_tick / last_output_tick;
expand complete_state_hash() to all future-causal deterministic state;
freeze source/protocol hashes at run start;
add checkpoint-with-live-telemetry equivalence test;
clean/archive stale pre-hardening artifacts.

Then run:

pytest -q
python main.py validate
python main.py run experiments/v2-001.yaml

There are no GitHub CI statuses attached to the latest commit, so I can inspect the tests/code but cannot independently confirm your local pytest result from GitHub right now.

If all of that passes, I would declare:

Cognition-v2 Phase 0 frozen
	​


and the next architectural work becomes Phase 1 plasticity semantics, starting with fixing genuine next-signal learning before we ask whether the spheres can adapt.