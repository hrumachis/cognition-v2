Yes. I think we have enough now to freeze the **scientific premise** of `cognition-v2`.

The central idea should be stronger than “a new neural architecture”:

[
\boxed{
\text{Build a minimal computational organism that can construct its own cognitive organization.}
}
]

We should **not** hard-code abstraction, logic, memory types, world models, strategy, personality, or goals as separate faculties. Those are hypotheses about what intelligence looks like from the outside. `cognition-v2` should instead provide a small immutable physics—signals, neural spheres, persistence, module construction, time, resources and external sockets—and investigate what organizations emerge.

Existing research independently supports parts of this direction: sparse mixture-of-experts shows learned conditional routing; Neural Turing Machines and Differentiable Neural Computers show learned interaction with external memory; HyperNetworks show one network generating parameters for another; neural cellular automata have been used to grow networks; and Adaptive Computation Time shows that computation duration itself can be learned. None of these by itself is the architecture below. ([arXiv][1])

# 1. Specification lock

Before implementation, I would establish the following as the **v2 founding decisions**.

| Question                                                                | v2 decision                                                                                        |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| What is the model fundamentally?                                        | A dynamically changing graph of neural **spheres/modules** exchanging signals                      |
| Is a sphere a visualization metaphor?                                   | No. A sphere is an actual modular neural network. 3D visualization is optional/future              |
| Are Logic, Memory, Strategy, World Model built in?                      | **No**                                                                                             |
| What is built in?                                                       | Signals, time, spheres, connections, persistence, resources, external sockets, module construction |
| Can the model create modules?                                           | Yes                                                                                                |
| Can it destroy modules?                                                 | Self-created modules: yes. Protected initial spheres/kernel: no                                    |
| Can it modify the Workbench?                                            | No                                                                                                 |
| Can it modify host source code?                                         | No                                                                                                 |
| Can modules be computation and memory simultaneously?                   | Yes; this is fundamental                                                                           |
| Are short/long-term memory types built in?                              | No                                                                                                 |
| Is there a global reward scalar?                                        | **No**                                                                                             |
| Can modules receive arbitrary signals?                                  | Yes, subject to socket permissions                                                                 |
| Can modules emit signals voluntarily?                                   | Yes                                                                                                |
| Can modules choose where to route them?                                 | Yes                                                                                                |
| Is signal provenance trustworthy?                                       | Kernel stamps actual source/time; modules cannot forge it                                          |
| Is there a global controller?                                           | No immutable cognitive controller; an initial learnable output/routing layer exists                |
| How does self-construction occur?                                       | Through an immutable Module Workbench                                                              |
| How are Workbench programs represented?                                 | Small binary/assembly instruction language                                                         |
| Can new modules connect directly to protected core spheres?             | No                                                                                                 |
| Can protected core spheres learn?                                       | Yes; internal weights can learn, topology/protected interfaces cannot be replaced                  |
| Is CPU/resource efficiency a reward?                                    | No; it is a signal/measurement channel                                                             |
| Does the model have goals imposed by kernel?                            | No general synthetic “desire currency”                                                             |
| Can environments produce consequence/error signals?                     | Yes                                                                                                |
| Can learning use prediction/error signals?                              | Yes, locally                                                                                       |
| Can the model later invent memory arrangements humans cannot interpret? | Explicitly allowed                                                                                 |
| Can a local LLM bootstrap the organism?                                 | Later, through an external socket; not required for the first experiment                           |
| Initial target hardware                                                 | Work laptop                                                                                        |
| 3D visualization                                                        | Deferred                                                                                           |

That is enough specification to start.

There are other questions—whether spherical topology beats learned sparse graphs, which plasticity rules work, whether three protected seeds are optimal—but these should **not be decided philosophically**. They become experimental variables.

---

# 2. Operational objective

“Pure intelligence” should remain the long-term ambition, not an experimental metric.

For engineering, define the target as:

> **An adaptive system capable of constructing, maintaining, selecting, combining and retiring persistent computational structures from experience, such that its ability to model, predict, transform and act improves across previously unseen tasks without us prescribing cognitive faculties.**

Long-term, we would want:

[
\text{experience}
\rightarrow
\text{structural change}
\rightarrow
\text{better future computation}.
]

And eventually:

[
\text{experience about its own computation}
\rightarrow
\text{better computational organization}.
]

The strongest eventual test is not:

[
\text{benchmark score increases}.
]

It is:

[
\boxed{
C(T_i\mid K_{i-1})
<
C(T_i\mid K_0)
}
]

where (C) is compute required to handle a task and (K) is accumulated internal organization.

Past experience should make related future cognition **cheaper and/or more capable**.

---

# 3. Fundamental mathematical object

An organism at time (t):

[
\boxed{
O_t=(M_t,E_t,Q_t,X_t)
}
]

where:

* (M_t): set of modules/spheres;
* (E_t): inter-module connections;
* (Q_t): pending signal/event queue;
* (X_t): external socket state.

A module:

[
M_i=(N_i,H_i,\Theta_i,P_i,F_i,U_i)
]

where:

* (N_i): number of neural points;
* (H_i): transient state;
* (\Theta_i): persistent parameters/weights;
* (P_i): sockets/ports;
* (F_i): signal-processing dynamics;
* (U_i): local plasticity dynamics.

This is deliberately generic.

A “memory” is not another object type.

If (H_i) or (\Theta_i) preserves information that changes future computation, then that module **functions as memory**.

---

# 4. The immutable kernel

The kernel is not intelligent.

Think of it as the physics of Cognition's universe.

It owns only:

```text
Kernel
├── deterministic/event scheduler
├── signal transport
├── timestamps / causal ordering
├── authentic signal provenance
├── module identity
├── external socket permissions
├── module isolation
├── resource accounting
├── persistence/checkpoints
├── protected-module enforcement
├── numerical safety
└── Module Workbench execution
```

It should **not** contain:

```text
reason()
plan()
remember()
abstract()
decide_strategy()
world_model()
goal()
emotion()
```

If such behaviors appear, they should come from organization above the kernel.

---

# 5. Signals

Signals are the primary interaction mechanism.

Initial representation:

```text
Signal
    id
    source_module
    source_socket
    destination_module/socket
    payload vector
    timestamp
    causal_parent
```

Later we can add structured signal channels.

The kernel owns:

```text
source
timestamp
causal ordering
```

The emitting module owns:

```text
payload
destination
whether to emit
when to emit
```

A module may emit:

[
0,1,\ldots,n
]

signals following an activation.

That is important: computation is not strictly feed-forward.

---

# 6. Internal and external sockets

Two classes.

### Internal sockets

Module ↔ module communication.

Examples:

```text
Sphere A → Sphere B
Sphere C → Program Module
Program Module → Sphere A
```

### External sockets

Interfaces to the organism's environment:

```text
input stream
text
files
sensor
tool
LLM
environment state
output/action
```

External sockets are kernel-controlled capabilities.

A neural sphere can propose:

```text
emit signal → external.output
```

but the immutable socket layer determines whether that capability exists.

This cleanly separates cognition from environment permissions.

---

# 7. Neural Sphere

A sphere is a modular recurrent neural system with an interface surface.

For v2.0:

```text
NeuralSphere
    N interface/neural points
    recurrent internal state
    trainable internal weights
    trainable port weights
    local plasticity
    activation state
    persistence state
```

Do not require literal 3D geometry internally.

“Spherical” initially means:

1. a bounded module;
2. a set of connection/interface points;
3. recurrent internal computation;
4. structured inter-sphere projections.

Future visualization can draw it as an actual sphere.

---

# 8. Your harmonic connection rule

This is an interesting architectural hypothesis and worth implementing as **Topology A**.

For connected spheres with sizes (N_A,N_B), require:

[
r=
\frac{\max(N_A,N_B)}
{\min(N_A,N_B)}
]

to be an integer:

[
r\in{1,\ldots,10}.
]

So these are legal:

[
100\leftrightarrow100
]

[
100\leftrightarrow200
]

[
100\leftrightarrow500
]

[
100\leftrightarrow1000.
]

But:

[
100\leftrightarrow350
]

would not use the simple harmonic connector.

When the large sphere is (k) times larger, each smaller-side interface point corresponds to a fan of (k) larger-side points.

Example:

```text
A: 100 points

      one weighted projection
              │
             / \
            /   \
B:       p0     p1

B: 200 points
```

for (k=2).

This makes topology structurally regular.

But it must remain an **experimental hypothesis**.

Later compare against:

* arbitrary sparse mappings;
* learned projections;
* random sparse projections.

---

# 9. Connection semantics

I would keep three properties distinct:

[
(\text{direction},\text{weight},\text{fan ratio}).
]

For example:

```text
A → B
ratio = 5
weight = -0.73
```

Do not encode direction using the sign.

Signed weight:

[
w\in[-1,1]
]

means inhibitory/excitatory or negative/positive influence.

Direction remains explicit.

That gives much cleaner mathematics and allows:

[
A\rightarrow B
]

and separately:

[
B\rightarrow A
]

with unrelated learned strengths.

---

# 10. Initial organism

For the laptop experiment, keep it small.

### Protected inner seed

Three spheres:

```text
Core-0: 100
Core-1: 100
Core-2: 100
```

Do **not** call them:

```text
logic
emotion
creativity
```

They get identities only.

Their weights are learnable.

Their topology and protected status are immutable.

Self-created modules cannot attach directly to them.

They interact through predefined gateway connections.

---

### Middle field

Start with perhaps:

```text
Middle-0: 200
Middle-1: 200
Middle-2: 500
Middle-3: 500
```

Initial maximum:

[
10
]

middle spheres.

Eventually that limit becomes a resource limit rather than a semantic rule.

This is where most early reorganization can occur.

---

### Outer field

Initially:

```text
Input sphere
Output/routing sphere
```

possibly plus modality-specific adapters later.

Outer spheres interact with external sockets.

They are learnable.

New outer spheres may be created by the Workbench.

---

# 11. Output sphere layer

This is important enough to define explicitly.

The output layer does **not merely convert hidden state to logits**.

It receives:

* internal signals;
* external socket state;
* module availability;
* potentially resource/time signals.

And it can emit:

1. external signals;
2. internal routing signals;
3. module activation requests;
4. later, Workbench requests.

So initially:

```text
Internal activity
      ↓
Output Sphere
   ├── external output socket
   ├── internal sphere A
   ├── internal sphere B
   └── workbench request socket
```

This means the output sphere begins as something resembling attention/controller/routing.

But we shouldn't declare:

> “This is the permanent executive.”

Later the organism may create additional routing modules and distribute this functionality.

The initial output sphere is merely a bootstrap mechanism.

---

# 12. No single global reward currency

I agree with your concern.

The kernel should not contain:

```text
utility += 1
model objective = maximize utility
```

and make all cognition subordinate to it.

Instead, environments/modules produce **signal channels**.

For example:

```text
prediction mismatch
external response
time
CPU usage
memory usage
novel event
repetition
internal conflict
signal congestion
task outcome
```

These are facts/events.

An immutable efficiency sensor can say:

```text
this operation consumed 314 µs
```

rather than:

```text
-0.314 BADNESS
```

The distinction matters.

---

# 13. But plasticity still needs a mechanism

Removing global reward does not remove learning dynamics.

Something must determine:

[
\Theta_t\rightarrow\Theta_{t+1}.
]

For the first implementation, I would use **local multi-signal plasticity**.

Each sphere updates according to locally available information:

[
\Delta\Theta_i
==============

U_i(
H_i,
S_{\mathrm{in}},
S_{\mathrm{out}},
S_{\mathrm{modulatory}},
\Delta t
).
]

No universal scalar is required.

Initial learning mechanisms can include:

* local next-signal prediction;
* reconstruction;
* correlation/Hebbian-like updates;
* homeostatic activity regulation.

Prediction-driven systems that do not depend solely on an externally supplied reward have substantial precedent; active-inference research is one example of architectures explicitly studied independently of extrinsic reward. ([arXiv][2])

Critically, **plasticity itself should later become evolvable/configurable**, rather than remaining one sacred update rule.

---

# 14. Module Workbench

This is the other immutable component.

The model cannot modify the Workbench.

It can submit programs to it.

Workbench capabilities:

```text
CREATE
CLONE
CONNECT
DISCONNECT
RESIZE
COMPOSE
FREEZE
UNFREEZE
RETIRE
INSPECT
```

Permissions:

```text
protected core:
    no delete
    no resize
    no direct new connection
    no topology replacement

Workbench:
    immutable

self-created modules:
    CRUD allowed

outer/middle bootstrap modules:
    controlled mutation allowed
```

---

# 15. Binary Module Assembly

This deserves two layers.

## A. Structural Workbench instructions

Binary-encoded fixed instructions such as:

```text
00000001 CREATE
00000010 CONNECT
00000011 DISCONNECT
00000100 CLONE
00000101 RESIZE
00000110 COMPOSE
00000111 RETIRE
```

Operands identify modules/sockets/parameters.

This modifies organism topology.

## B. Module computational instructions

For non-neural program modules:

```text
READ
WRITE
ACCUMULATE
ADD
MULTIPLY
COMPARE
GATE
BRANCH
DELAY
EMIT
CALL
RETURN
```

Again binary encoded.

The important property is not literal zeros and ones.

It is that the instruction language is:

[
\boxed{\text{small + compositional + executable + learnable}}
]

rather than giving the model Python.

---

# 16. Program modules

Do not restrict the organism to neural spheres.

Allow another generic module:

```text
ProgramModule
```

executing Workbench-approved binary programs.

Why?

Because neural networks are excellent at distributed approximation, while discovered symbolic/procedural computations may sometimes be much cheaper as explicit programs.

Then Cognition can potentially decide whether a reusable computation should live as:

```text
neural weights
```

or:

```text
executable module
```

or some hybrid.

That is central to the project.

---

# 17. Memory emerges from module dynamics

Do not create:

```text
ShortTermMemory
LongTermMemory
SemanticMemory
```

as types.

Instead expose properties such as:

```text
state persistence
weight plasticity
recurrence
capacity
decay
write sensitivity
read routing
```

Then we may observe:

```text
Module A
    retains transient state for milliseconds

Module B
    maintains stable associative patterns

Module C
    stores event sequences

Module D
    contains executable procedures
```

Humans might call those:

```text
working
semantic
episodic
procedural
```

But Cognition never needed those categories.

Memory-augmented neural systems already show that learned controllers can learn to interact with external read/write memory, including structured tasks; the v2 question goes further by asking whether memory organization itself can become dynamically constructed. ([arXiv][3])

---

# 18. Module creation becomes memory creation

This is one of your strongest ideas.

Suppose some neural dynamics repeatedly solve a useful problem.

The organism may create:

```text
Module M73
```

containing that organization.

Now M73 is simultaneously:

[
\boxed{\text{memory of a discovered solution}}
]

and:

[
\boxed{\text{a computation that can be executed again}}.
]

This unifies procedural knowledge and computation.

Eventually:

[
M_{84}=\operatorname{compose}(M_{12},M_{17},M_{33}).
]

The model can accumulate an ecology of reusable cognitive machinery.

---

# 19. Cognitive traces

Every meaningful event should be observable by a trace system:

```text
time
input signal
sphere activation
signal routing
Workbench operation
module creation
module deletion
weights changed
external output
resources consumed
```

But traces are not automatically fed back into cognition.

Expose them through an internal telemetry socket.

The organism can decide whether to listen.

Then it may eventually construct modules that reason about its own behavior.

That is how a **self-model** can emerge without hard-coding a `SelfModel`.

---

# 20. Meta-self

Your “meta-self sphere” should therefore **not initially be a mandatory named faculty**.

Instead provide:

```text
internal telemetry socket
```

containing information such as:

```text
currently active modules
recent signal traffic
current resource consumption
module graph
recent structural changes
external interaction state
```

One initial learnable sphere can listen to this.

We may call it:

```text
Meta-0
```

not “self.”

If its dynamics eventually become useful for monitoring the organism itself, then scientifically we can describe that as emerging self-modeling.

---

# 21. Time

Time belongs to the immutable physics.

Every signal has:

[
t,\Delta t.
]

Modules may also receive an optional timing socket.

Then the organism can learn representations for:

* periodicity;
* temporal distance;
* causality;
* duration;
* sequences;
* anticipation.

Do not force one dedicated “time sphere.”

Let temporal modules emerge.

---

# 22. Realtime dynamical cognition

The runtime should be **event-driven**, not one global transformer forward pass.

Conceptually:

```text
signal arrives
     ↓
sphere activates
     ↓
state changes
     ↓
zero/many signals emitted
     ↓
other modules activate
     ↓
...
```

So at any instant:

[
O_t
]

is a continuously changing internal configuration.

This is much closer to what you mean by multidimensional realtime dynamical thinking.

For reproducibility on the laptop, however, the actual engine should use deterministic logical microticks.

So:

```text
real-time semantics
+
deterministic simulated event scheduler
```

for v2.

Later actual wall-clock asynchronous operation can be enabled.

---

# 23. Resource signals

Kernel measures:

```text
CPU time
memory
signal count
queue depth
module count
parameter count
latency
```

It exposes them through a read-only signal socket.

It does **not** impose:

[
\min CPU
]

as the organism's universal purpose.

A later learned module may discover:

> “For situation X, cheaper computation is preferable.”

That's qualitatively different from reward hacking around a universal energy currency.

---

# 24. External LLM bootstrap

Do not begin here.

Eventually attach:

```text
Teacher socket
```

to a local model.

The external model could generate:

* signals;
* demonstrations;
* language associations;
* module traces;
* environmental responses.

But it remains external.

It does not directly alter sphere weights.

That preserves the experimental distinction:

[
\text{teacher information}
\neq
\text{Cognition architecture}.
]

A 12B teacher is unnecessary for proving the substrate on a laptop.

---

# 25. What should be able to self-construct?

Progressively:

### Stage A

Connection weights.

### Stage B

Signal routing.

### Stage C

New connections.

### Stage D

New neural spheres.

### Stage E

New program modules.

### Stage F

Composite modules.

### Stage G

New plasticity configurations.

### Stage H

Module ecologies specializing dynamically.

Do not enable everything on day one.

Otherwise when behavior changes we will have no idea which mechanism caused it.

---

# 26. Project architecture

I would use:

```text
cognition-v2/
│
├── kernel/
│   ├── signal.py
│   ├── scheduler.py
│   ├── sockets.py
│   ├── module_registry.py
│   ├── permissions.py
│   ├── resources.py
│   ├── persistence.py
│   └── workbench.py
│
├── substrate/
│   ├── module.py
│   ├── sphere.py
│   ├── connections.py
│   ├── plasticity.py
│   ├── program_module.py
│   └── binary_vm.py
│
├── organism/
│   ├── organism.py
│   ├── topology.py
│   ├── protected_seed.py
│   └── telemetry.py
│
├── environments/
│   ├── base.py
│   ├── signal_prediction.py
│   ├── sequence.py
│   ├── routing.py
│   └── construction.py
│
├── experiments/
│   ├── protocols/
│   └── runs/
│
├── storage/
│   ├── state.py
│   ├── traces.py
│   └── snapshots.py
│
├── tests/
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SCIENTIFIC_PROTOCOL.md
│   └── INVARIANTS.md
│
└── main.py
```

No `logic/`.

No `memory/`.

No `strategy/`.

No `world_model/`.

If those directories eventually appear, it should be because **experiments justify introducing a discovered abstraction into the implementation**, not because we assumed them at project birth.

---

# 27. Laptop implementation

Use Python + PyTorch initially.

No distributed infrastructure.

No external database initially.

A model around:

```text
3 × 100 protected core points
4 × 200–500 middle
1 × 100–200 input
1 × 100–200 output
```

is tiny by modern neural-network standards.

The computational problem will be dynamic routing/scheduling, not matrix capacity.

Keep everything CPU-capable first.

GPU should be optional.

We want:

```bash
python main.py run experiments/v2-001.yaml
```

to work on the laptop.

---

# 28. Phase 0 — substrate validation

No learning yet.

Test:

* signals route correctly;
* recurrent spheres are stable;
* separate modules cannot corrupt one another;
* timing is deterministic;
* fan projections are correct;
* Workbench permissions work;
* protected core cannot be removed;
* module persistence works;
* two identical seeds reproduce identical traces.

If Phase 0 fails, nothing above it is scientifically meaningful.

---

# 29. Phase 1 — local adaptation

Enable sphere plasticity.

Environment produces structured signal sequences.

Question:

> Can the organism's internal dynamics become predictive without a global reward?

Measure externally:

[
\text{next-signal prediction error}
]

but do not necessarily feed that measurement as a universal reward.

---

# 30. Phase 2 — learned routing

Multiple signal patterns require different internal processing.

Allow the output/routing sphere to decide:

[
\text{which module receives what}.
]

Question:

> Do modules spontaneously specialize?

This directly relates to conditional computation; learned routing among expert sub-networks is already known to be useful in conventional architectures, giving us a useful baseline. ([arXiv][1])

---

# 31. Phase 3 — memory emergence

Expose temporal tasks where retained information matters.

Do **not** create a memory module.

Ask:

> Does the organism develop persistent structures because persistence is useful?

Measure:

* information retention;
* interference;
* recall;
* representation persistence;
* parameter/state locality.

Then inspect whether particular spheres have become memory-like.

---

# 32. Phase 4 — self-construction

Enable:

```text
CREATE
CONNECT
CLONE
RETIRE
```

through Workbench.

Question:

> Can the organism improve by modifying its own module graph?

Compare against identical organisms whose topology is frozen.

This is the first central `cognition-v2` experiment.

---

# 33. Phase 5 — module crystallization

Allow useful recurrent computational patterns to be converted into persistent new modules.

Question:

> Can a successful computation become reusable structure?

This is the direct descendant of Cognition-v1 abstraction promotion.

The new object is no longer:

```text
SK schema
```

but:

```text
computational module.
```

---

# 34. Phase 6 — procedural self-improvement

Record internal computational traces.

Allow modules to detect reusable sequences such as:

```text
route A
→ invoke B
→ transform C
→ compare D
```

and construct a new reusable module implementing that sequence.

Then test:

[
\boxed{
\text{Can cognition learn abstractions over cognition?}
}
]

This is where the project becomes qualitatively different.

---

# 35. Phase 7 — multiple representation ecologies

Later permit different module architectures:

```text
neural sphere
program
graph processor
associative memory
neural-generated program
```

Do not tell Cognition what each is “for.”

Let routing and experience determine their use.

Hypernetworks show that neural systems can generate weights for other neural systems; developmental neural systems have also been studied as ways to grow network structures. Those results make module generation scientifically plausible enough to test, but they do not answer whether the proposed open-ended ecology will work. ([arXiv][4])

---

# 36. Scientific measurements

Externally measure, but don't make them all rewards:

### Capability

[
\text{task performance}
]

### Adaptation

[
\Delta\text{performance after experience}
]

### Transfer

[
\text{performance on unseen related tasks}
]

### Efficiency

[
\frac{\text{useful computation}}{\text{CPU/memory/signals}}
]

### Structural growth

```text
modules created
modules retained
modules retired
connections
specialization
```

### Memory emergence

```text
retention horizon
interference
recall
persistent information
```

### Modular specialization

Estimate whether different modules become selectively active for different signal regimes.

### Cumulative intelligence

Most important:

[
C(T\mid K_{\text{experienced}})
]

against:

[
C(T\mid K_{\text{fresh}}).
]

---

# 37. Scientific controls

Every architectural claim needs an ablation.

Examples:

**Dynamic modules vs fixed graph**

[
D \text{ vs } F
]

**Harmonic sphere projections vs random sparse**

[
H \text{ vs } R
]

**Self-routing vs fixed routing**

[
SR \text{ vs } FR
]

**Persistent state vs reset state**

[
P \text{ vs } NP
]

**Module construction vs no construction**

[
MC \text{ vs } NMC.
]

Otherwise we'll be unable to tell whether complexity is doing anything.

---

# 38. Hard invariants

These belong in `INVARIANTS.md`.

The model can never modify:

```text
kernel executable
Workbench implementation
permission system
resource meter
source provenance mechanism
protected-seed existence
external-socket enforcement
```

It can modify:

```text
weights
states
routing
self-created topology
self-created modules
self-created programs
later: plasticity programs
```

Protected seed spheres:

```text
cannot be deleted
cannot be resized
cannot gain arbitrary direct connections
```

but remain learnable internally.

---

# 39. What we deliberately do NOT specify

This is perhaps the most important section.

We do **not** specify that the organism must have:

```text
logic
abstraction
goals
strategy
short-term memory
long-term memory
world model
attention
emotion
self
creativity
reasoning
```

Those are observable hypotheses.

If stable computational organizations emerge that correspond to them, interesting.

If something better and alien emerges, **even more interesting**.

The purpose of this project is precisely not to force intelligence into a human ontology.

---

# 40. The foundational research hypothesis

I would write the project thesis approximately as:

> **Intelligence may emerge from persistent adaptive computational modules that can exchange signals, modify their internal dynamics, dynamically route computation, and construct reusable new modules from experience, without requiring human-defined cognitive faculties or a universal scalar reward.**

And the stronger long-term hypothesis:

> **A sufficiently expressive self-constructing modular substrate may discover representational and computational organizations that function as memory, abstraction, prediction, inference and strategy—or alternatives to those concepts—based on their usefulness across ongoing interaction.**

That's the actual research program.

The next practical step should therefore **not** be implementing all 40 sections simultaneously. The first code milestone should be just **Kernel + Signal + NeuralSphere + deterministic scheduler + harmonic connection + protected seed + external input/output sockets**, with absolutely no self-construction or LLM yet. Once that substrate is mechanically correct, we add plasticity, then routing, then Workbench creation one capability at a time.

[1]: https://arxiv.org/abs/1701.06538?utm_source=chatgpt.com "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
[2]: https://arxiv.org/abs/1806.08083?utm_source=chatgpt.com "Expanding the Active Inference Landscape: More Intrinsic Motivations in the Perception-Action Loop"
[3]: https://arxiv.org/abs/1410.5401?utm_source=chatgpt.com "Neural Turing Machines"
[4]: https://arxiv.org/abs/1609.09106?utm_source=chatgpt.com "HyperNetworks"
