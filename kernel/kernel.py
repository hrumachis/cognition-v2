"""The immutable physics of Cognition's universe.

Owns scheduling, transport, provenance, identity, sockets, isolation,
resource accounting, persistence, protected-module enforcement, numerical
safety, and Workbench execution. Does not own reason/plan/remember/goal.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from kernel.errors import (
    FeatureDisabled,
    NumericalSafetyError,
    PermissionDenied,
    ProtectedViolation,
    ResourceLimit,
)
from kernel.module_registry import ModuleRegistry
from kernel.permissions import Field, Origin, PermissionGuard
from kernel.resources import DeterministicTelemetry, ExternalDiagnostics, ResourceMeter
from kernel.scheduler import Scheduler
from kernel.signal import (
    KERNEL_MODULE_ID,
    Activation,
    EmissionRequest,
    Signal,
    clone_payload,
    payload_is_safe,
)
from kernel.sockets import (
    ENV_INPUT,
    ENV_OUTPUT,
    KERNEL_RESOURCES,
    KERNEL_TELEMETRY,
    KERNEL_WORKBENCH,
    KERNEL_WORKBENCH_RESULT,
    EXTERNAL_SOCKETS,
    SOCKET_ACCESS,
    Access,
    Socket,
    SocketDirection,
    SocketKind,
    SocketSpace,
)
from kernel.workbench import Workbench
from kernel.config import FeatureFlags, OrganismConfig
from storage.hashing import tensor_hex
from storage.traces import TraceLog
from substrate.binary_vm import Instruction
from substrate.connections import Connection, TopologyKind, harmonic_ratio, line_weights
from substrate.module import ActivationContext, Module, PlasticityContext
from substrate.program_module import ProgramModule
from substrate.sphere import NeuralSphere


class Kernel:
    def __init__(self, config: OrganismConfig) -> None:
        self.config = config
        self.flags: FeatureFlags = config.flags
        self.device = torch.device(config.device)
        self.dtype = torch.float64 if config.dtype == "float64" else torch.float32
        self.registry = ModuleRegistry(max_modules=config.max_modules)
        self.scheduler = Scheduler(max_queue=config.max_queue)
        self.sockets = SocketSpace()
        self.permissions = PermissionGuard()
        self.resources = ResourceMeter()
        self.traces = TraceLog()
        self.workbench = Workbench(self)
        self.connections: List[Connection] = []
        self._edges: Dict[int, List[Connection]] = defaultdict(list)
        self._incoming: Dict[int, List[Connection]] = defaultdict(list)
        self._next_connection_id = 1
        self._signal_seq = 1
        self._activation_seq = 1
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(config.seed)
        self._last_outputs: List[torch.Tensor] = []
        self._sparse_widths: List[int] = []
        self._sparse_index: int = 0
        self._sparse_choice_seq: int = 0

    @property
    def clock(self) -> int:
        return self.scheduler.clock

    def generator_for(self, module_id: int) -> torch.Generator:
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.config.seed * 1_000_003 + module_id * 9176) & 0xFFFFFFFF)
        return gen

    def _construct_sphere(
        self,
        module_id: int,
        name: str,
        n_points: int,
        field: Field,
        origin: Origin,
        protected: bool,
        anchor: bool,
        generator: torch.Generator,
    ) -> NeuralSphere:
        return NeuralSphere(
            module_id,
            name,
            n_points,
            field=field,
            origin=origin,
            protected=protected,
            anchor=anchor,
            device=self.device,
            dtype=self.dtype,
            leak=self.config.leak_for(field),
            spectral_radius=self.config.spectral_radius,
            emission_threshold=self.config.emission_threshold,
            generator=generator,
            plasticity=self.config.resolved_plasticity_for(field),
            sphere_neighbors=self.config.sphere_neighbors,
            sphere_geometry=self.config.sphere_geometry,
            learnable_geometry=bool(self.flags.learnable_geometry),
            lr_geom=self.config.geometry_lr_for(field),
            knn_recompute_every=int(self.config.geometry.knn_recompute_every),
            knn_algorithm=str(self.config.geometry.knn_algorithm),
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def spawn_module(
        self,
        *,
        kind: str,
        n_points: int,
        field: Field,
        origin: Origin,
        protected: bool = False,
        anchor: bool = False,
        name: Optional[str] = None,
        module_id: Optional[int] = None,
        program: bytes = b"",
    ) -> Module:
        self._check_n_points(n_points)
        mid = module_id if module_id is not None else self.registry.allocate_id()
        if name is None:
            prefix = "Program" if kind == "program" else field.value.capitalize()
            name = f"{prefix}-{mid}"
        if kind == "program":
            if origin is Origin.SELF_CREATED and not (
                self.flags.program_modules or self.flags.workbench_compose
            ):
                raise FeatureDisabled("program modules are disabled for this phase")
            module: Module = ProgramModule(
                mid,
                name,
                n_points,
                program,
                field=field,
                origin=origin,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            module = self._construct_sphere(
                mid,
                name,
                n_points,
                field,
                origin,
                protected,
                anchor,
                self.generator_for(mid),
            )
            if name == "Output":
                module.is_router = True
        module.anchor = anchor
        self.registry.register(module)
        self.sockets.register(
            Socket(
                name="interface",
                kind=SocketKind.INTERNAL,
                direction=SocketDirection.INOUT,
                dim=n_points,
                owner_module=mid,
            )
        )
        self.traces.record(self.clock, "create", module=name, id=mid, n=n_points)
        return module

    def connect(
        self,
        source: Module,
        dest: Module,
        *,
        weight: float,
        frozen: bool = False,
        initial: bool = False,
        source_socket: str = "interface",
        dest_socket: str = "interface",
    ) -> Connection:
        self.permissions.check_connect(source, dest, initial=initial)
        for conn in self._edges.get(source.id, []):
            if (
                conn.dest_id == dest.id
                and conn.source_socket == source_socket
                and conn.dest_socket == dest_socket
            ):
                raise PermissionDenied(
                    f"duplicate edge {source.name}->{dest.name} "
                    f"({source_socket}->{dest_socket})"
                )
        ratio = harmonic_ratio(source.n_points, dest.n_points)
        weights = line_weights(
            source.n_points,
            dest.n_points,
            weight,
            device=self.device,
            dtype=self.dtype,
        )
        conn = Connection(
            id=self._next_connection_id,
            source_id=source.id,
            dest_id=dest.id,
            source_socket=source_socket,
            dest_socket=dest_socket,
            source_n=source.n_points,
            dest_n=dest.n_points,
            weights=weights,
            fan_ratio=ratio,
            topology=TopologyKind.HARMONIC,
            frozen=frozen,
            weights_learnable=False,
        )
        self._next_connection_id += 1
        self.connections.append(conn)
        self._edges[source.id].append(conn)
        self._incoming[dest.id].append(conn)
        self.traces.record(
            self.clock,
            "connect",
            src=source.name,
            dest=dest.name,
            weight=conn.weight,
            ratio=ratio,
            frozen=frozen,
        )
        return conn

    def disconnect(self, source_id: int, dest_id: int) -> int:
        remaining: List[Connection] = []
        removed = 0
        for conn in self.connections:
            if conn.source_id == source_id and conn.dest_id == dest_id:
                src = self.registry.get(source_id)
                dst = self.registry.get(dest_id)
                self.permissions.check_disconnect(src, dst, conn.frozen)
                removed += 1
                self.traces.record(
                    self.clock, "disconnect", src=src.name, dest=dst.name, id=conn.id
                )
            else:
                remaining.append(conn)
        self.connections = remaining
        self._rebuild_indices()
        return removed

    def clone_module(self, source: Module) -> Module:
        clone = self.spawn_module(
            kind="program" if isinstance(source, ProgramModule) else "sphere",
            n_points=source.n_points,
            field=source.field if source.field is not Field.CORE else Field.MIDDLE,
            origin=Origin.SELF_CREATED,
            protected=False,
            name=f"{source.name}-clone",
            program=bytes(getattr(source, "program", b"")),
        )
        tensors = {}
        tensors.update(source.parameters())
        tensors.update(source.state_tensors())
        clone.load_tensors({k: v.detach().clone() for k, v in tensors.items()})
        return clone

    def resize_module(self, module: Module, new_n: int) -> None:
        self.permissions.check_resize(module)
        self._check_n_points(new_n)
        # Incident connections would break harmonic ratios; refuse if any exist.
        incident = [c for c in self.connections if module.id in (c.source_id, c.dest_id)]
        if incident:
            raise PermissionDenied("cannot resize a module that still has connections")
        if isinstance(module, NeuralSphere):
            gen = self.generator_for(module.id + 17)
            replacement = self._construct_sphere(
                module.id,
                module.name,
                new_n,
                module.field,
                module.origin,
                False,
                module.anchor,
                gen,
            )
            replacement.capabilities = set(module.capabilities)
            self.registry._modules[module.id] = replacement
        else:
            module.n_points = new_n
            module.H = torch.zeros(new_n, device=self.device, dtype=self.dtype)

    def retire(self, module_id: int) -> None:
        module = self.registry.get(module_id)
        self.permissions.check_retire(module)
        self.connections = [
            c for c in self.connections if c.source_id != module_id and c.dest_id != module_id
        ]
        self._rebuild_indices()
        self.sockets.drop_module(module_id)
        self.registry.drop(module_id)
        self.traces.record(self.clock, "retire", module=module.name, id=module_id)

    def grant(self, module: Module, *external_names: str) -> None:
        module.grant(*external_names)
        for name in external_names:
            self.sockets.grant(module.id, name)
            if Access.EMIT in SOCKET_ACCESS.get(name, frozenset()):
                ensure = getattr(module, "ensure_actuator", None)
                if callable(ensure):
                    ensure(name)

    def _check_n_points(self, n_points: int) -> None:
        if n_points <= 0:
            raise PermissionDenied("n_points must be positive")
        cap = int(self.config.max_module_points)
        if n_points > cap:
            raise PermissionDenied(
                f"n_points {n_points} exceeds max_module_points {cap}"
            )

    def _rebuild_indices(self) -> None:
        self._edges = defaultdict(list)
        self._incoming = defaultdict(list)
        for conn in self.connections:
            self._edges[conn.source_id].append(conn)
            self._incoming[conn.dest_id].append(conn)

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def stamp(
        self,
        requester: Module,
        request: EmissionRequest,
        timestamp: int,
        *,
        causal_activation_id: Optional[int] = None,
    ) -> Signal:
        if request.delay < 1:
            raise NumericalSafetyError("signal delay must be ≥ 1 tick")
        payload = clone_payload(request.payload).to(device=self.device, dtype=self.dtype)
        if not payload_is_safe(payload):
            raise NumericalSafetyError("unsafe payload rejected")
        dest = request.destination_module
        dest_socket = request.destination_socket
        if dest_socket in EXTERNAL_SOCKETS or dest == KERNEL_MODULE_ID:
            self.permissions.check_external_emit(requester, dest_socket)
            if not self.sockets.can_emit_external(requester.id, dest_socket):
                raise PermissionDenied(
                    f"{requester.name} cannot emit to {dest_socket}"
                )
        elif dest not in self.registry:
            raise PermissionDenied(f"unknown destination module {dest}")
        sig = Signal(
            id=self._signal_seq,
            source_module=requester.id,
            source_socket=request.source_socket,
            destination_module=dest,
            destination_socket=dest_socket,
            payload=payload,
            timestamp=timestamp,
            causal_activation_id=causal_activation_id,
        )
        self._signal_seq += 1
        return sig

    def inject_external(
        self,
        socket_name: str,
        payload: torch.Tensor,
        *,
        destination: Optional[int] = None,
    ) -> List[Signal]:
        payload = clone_payload(payload).to(device=self.device, dtype=self.dtype)
        if not payload_is_safe(payload):
            raise NumericalSafetyError("external payload is not finite")
        targets: Iterable[int]
        if destination is not None:
            if not self.sockets.can_receive_external(destination, socket_name):
                raise PermissionDenied(
                    f"module {destination} is not subscribed to {socket_name}"
                )
            targets = [destination]
        else:
            targets = sorted(self.sockets.subscribers.get(socket_name, set()))
        stamped = []
        for dest_id in targets:
            if not self.sockets.can_receive_external(dest_id, socket_name):
                self.resources.mark_drop()
                continue
            sig = Signal(
                id=self._signal_seq,
                source_module=KERNEL_MODULE_ID,
                source_socket=socket_name,
                destination_module=dest_id,
                destination_socket="interface",
                payload=payload,
                timestamp=self.clock + 1,
                causal_activation_id=None,
            )
            self._signal_seq += 1
            try:
                self.scheduler.enqueue(sig)
            except ResourceLimit:
                self.resources.mark_drop()
                continue
            self.resources.mark_signal()
            stamped.append(sig)
        if socket_name == ENV_INPUT:
            self.resources.mark_input(self.clock)
            self.traces.record(
                self.clock,
                "input",
                socket=socket_name,
                payload_hash=tensor_hex(payload),
                n=int(payload.numel()),
            )
        return stamped

    def submit_workbench(self, inst: Instruction, requester_id: Optional[int] = None):
        return self.workbench.execute(inst, requester_id=requester_id)

    def _enqueue_workbench_result(
        self,
        requester_id: Optional[int],
        results: List,
        *,
        module_delta: int,
        connection_delta: int,
    ) -> None:
        if requester_id is None:
            return
        if not self.sockets.can_receive_external(requester_id, KERNEL_WORKBENCH_RESULT):
            return
        from kernel.workbench import encode_workbench_fact

        fact = encode_workbench_fact(
            results,
            module_delta=module_delta,
            connection_delta=connection_delta,
            device=self.device,
            dtype=self.dtype,
        )
        self.inject_external(
            KERNEL_WORKBENCH_RESULT, fact, destination=requester_id
        )
        self.traces.record(
            self.clock,
            "workbench_result",
            requester=requester_id,
            decode_valid=float(fact[0].item()),
            execution_ok=float(fact[2].item()),
            module_delta=int(module_delta),
            connection_delta=int(connection_delta),
        )

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------

    def step(self) -> int:
        """Advance one logical microtick. Returns the number of activations."""
        nxt = self.scheduler.peek_tick()
        if nxt is None:
            self.scheduler.advance_to(self.clock + 1)
            self._maybe_emit_telemetry()
            return 0
        if nxt > self.clock:
            self.scheduler.advance_to(nxt)
        tick = self.clock
        batch = self.scheduler.pop_tick(tick)
        if not batch:
            self.scheduler.advance_to(tick + 1)
            self._maybe_emit_telemetry()
            return 0

        by_dest: Dict[int, List[Signal]] = defaultdict(list)
        external_out: List[Signal] = []
        workbench_requests: List[Signal] = []
        for sig in batch:
            if sig.destination_socket == ENV_OUTPUT or sig.destination_module == KERNEL_MODULE_ID:
                if sig.destination_socket == ENV_OUTPUT:
                    external_out.append(sig)
                    continue
                if sig.destination_socket == KERNEL_WORKBENCH:
                    workbench_requests.append(sig)
                    continue
            if sig.destination_module == KERNEL_MODULE_ID:
                continue
            by_dest[sig.destination_module].append(sig)

        activations = 0
        for dest_id in sorted(by_dest):
            if dest_id not in self.registry:
                continue
            incoming = [
                replace(sig, payload=clone_payload(sig.payload)) for sig in by_dest[dest_id]
            ]
            module = self.registry.get(dest_id)
            incoming_ids = tuple(sig.id for sig in incoming)
            activation = Activation(
                activation_id=self._activation_seq,
                tick=tick,
                module_id=module.id,
                incoming_signal_ids=incoming_ids,
            )
            self._activation_seq += 1
            self._project_incoming(module, incoming)
            gated = self.config.routing.gated and getattr(module, "is_router", False)
            learned = self.config.routing.learned and getattr(module, "is_router", False)
            dests = (
                self._external_destinations(module)
                if gated
                else self._allowed_destinations(module)
            )
            ctx = ActivationContext(
                tick=tick,
                dt=1,
                allowed_destinations=dests,
                activation_id=activation.activation_id,
                incoming_signal_ids=incoming_ids,
                resource_vector=None,
                timing_vector=None,
            )
            t0 = time.perf_counter()
            try:
                requests = module.activate(incoming, ctx)
            except Exception as exc:  # noqa: BLE001
                self.traces.record(tick, "module_error", module=module.name, error=str(exc))
                requests = []
            self.resources.add_cpu(time.perf_counter() - t0)
            activations += 1
            self.traces.record(
                tick,
                "activation",
                module=module.name,
                id=module.id,
                activation_id=activation.activation_id,
                incoming=list(incoming_ids),
                n_in=len(incoming),
                state_hash=tensor_hex(module.H),
            )
            pred_mse = getattr(module, "_last_prediction_mse", None)
            if pred_mse is not None:
                extra = {}
                ch = getattr(module, "_last_channel_mse", None)
                if ch:
                    for name, val in zip(("A", "B", "C", "D"), ch):
                        extra[f"mse_{name}"] = float(val)
                self.traces.record(
                    tick,
                    "prediction_error",
                    module=module.name,
                    id=module.id,
                    field=module.field.value,
                    mse=float(pred_mse),
                    **extra,
                )
                if learned:
                    module.apply_routing_update(float(pred_mse), self.config.routing.lr_route)
            module.apply_plasticity(
                PlasticityContext(
                    tick=tick,
                    dt=1,
                    last_input=getattr(module, "_last_input", None),
                    last_output=module.H,
                    actual_next=None,
                )
            )
            if self.flags.plasticity:
                self.traces.record(tick, "weights", module=module.name)
            if gated:
                internal = (
                    self._learned_route(module)
                    if learned
                    else self._sparse_route(module)
                )
                cap = self.config.max_emissions_per_activation
                room = max(0, cap - len(requests))
                internal = internal[:room]
                if internal and payload_is_safe(module.H):
                    extra = [
                        EmissionRequest(
                            source_socket="interface",
                            destination_module=dest_id,
                            destination_socket=dest_socket,
                            payload=module.H.detach().clone(),
                            delay=1,
                        )
                        for dest_id, dest_socket in internal
                    ]
                    requests = list(requests) + extra
                    self.traces.record(
                        tick,
                        "route",
                        module=module.name,
                        n=len(internal),
                        dests=[d[0] for d in internal],
                    )
            self._dispatch_requests(
                module, requests, tick, causal_activation_id=activation.activation_id
            )

        for sig in external_out:
            self._last_outputs.append(sig.payload.detach().clone())
            self.resources.mark_output(tick)
            self.traces.record(
                tick,
                "output",
                src=sig.source_module,
                payload_hash=tensor_hex(sig.payload),
                causal_activation_id=sig.causal_activation_id,
            )
        for sig in workbench_requests:
            if not self.flags.workbench_active:
                continue
            from substrate.binary_vm import payload_to_blob

            blob = payload_to_blob(sig.payload)
            n_mod = len(self.registry)
            n_conn = len(self.connections)
            results = self.workbench.execute_blob(blob, requester_id=sig.source_module)
            self._enqueue_workbench_result(
                requester_id=sig.source_module,
                results=results,
                module_delta=len(self.registry) - n_mod,
                connection_delta=len(self.connections) - n_conn,
            )

        self.scheduler.advance_to(tick + 1)
        self._maybe_emit_telemetry()
        return activations

    def run(self, ticks: int) -> int:
        total = 0
        for _ in range(ticks):
            total += self.step()
        return total

    def run_until_idle(self, max_ticks: int = 256) -> int:
        total = 0
        for _ in range(max_ticks):
            if self.scheduler.empty():
                break
            total += self.step()
        return total

    def drain_outputs(self) -> List[torch.Tensor]:
        out = self._last_outputs
        self._last_outputs = []
        return out

    def _project_incoming(self, module: Module, incoming: Sequence[Signal]) -> None:
        if not isinstance(module, NeuralSphere):
            return
        for sig in incoming:
            projected = None
            for conn in self._incoming.get(module.id, []):
                if conn.source_id == sig.source_module:
                    try:
                        projected = conn.project(sig.payload)
                    except NumericalSafetyError:
                        projected = None
                    break
            if projected is None:
                # Kernel-originated, unmatched, or size-mismatched: crop/pad.
                projected = torch.zeros(module.n_points, device=self.device, dtype=self.dtype)
                n = min(sig.payload.numel(), module.n_points)
                projected[:n] = sig.payload[:n]
            module.accumulate_input(projected)

    def _external_destinations(self, module: Module) -> Tuple[Tuple[int, str], ...]:
        dests: List[Tuple[int, str]] = []
        if self.sockets.can_emit_external(module.id, ENV_OUTPUT):
            dests.append((KERNEL_MODULE_ID, ENV_OUTPUT))
        if self.sockets.can_emit_external(module.id, KERNEL_WORKBENCH) and (
            self.flags.workbench_active
        ):
            dests.append((KERNEL_MODULE_ID, KERNEL_WORKBENCH))
        return tuple(dests)

    def _allowed_destinations(self, module: Module) -> Tuple[Tuple[int, str], ...]:
        dests: List[Tuple[int, str]] = []
        for conn in self._edges.get(module.id, []):
            dests.append((conn.dest_id, conn.dest_socket))
        dests.extend(self._external_destinations(module))
        cap = self.config.max_emissions_per_activation
        return tuple(dests[:cap])

    def set_sparse_widths(self, widths: Sequence[int]) -> None:
        """Pair sparse routing to another arm's per-decision route widths."""
        self._sparse_widths = [max(1, int(w)) for w in widths]
        self._sparse_index = 0
        self._sparse_choice_seq = 0

    def _next_sparse_width(self, n_routes: int) -> int:
        if n_routes <= 0:
            return 0
        if self._sparse_widths:
            width = self._sparse_widths[self._sparse_index % len(self._sparse_widths)]
            self._sparse_index += 1
            return max(1, min(n_routes, width))
        return 1

    def _sparse_route(self, module: NeuralSphere) -> List[Tuple[int, str]]:
        edges = self._edges.get(module.id, [])
        if not edges:
            return []
        n = len(edges)
        k = self._next_sparse_width(n)
        self._sparse_choice_seq += 1
        gen = torch.Generator(device="cpu")
        gen.manual_seed(
            (self.config.seed * 1_000_003 + module.id * 9176 + self._sparse_choice_seq * 104729)
            & 0xFFFFFFFF
        )
        order = torch.randperm(n, generator=gen).tolist()
        return [(edges[i].dest_id, edges[i].dest_socket) for i in order[:k]]

    def _learned_route(self, module: NeuralSphere) -> List[Tuple[int, str]]:
        edges = self._edges.get(module.id, [])
        if not edges:
            return []
        n = len(edges)
        module.ensure_router(n, generator=self.generator_for(module.id + 31))
        scores = module.route_logits(n, use_prediction=self.config.routing.uses_prediction)
        chosen_idx = module.select_routes(n, scores, self.config.routing.threshold)
        return [(edges[i].dest_id, edges[i].dest_socket) for i in chosen_idx]

    def _dispatch_requests(
        self,
        module: Module,
        requests: Sequence[EmissionRequest],
        tick: int,
        *,
        causal_activation_id: int,
    ) -> None:
        for request in requests:
            if request.payload.abs().max().item() < self.config.drop_payload_eps:
                self.resources.mark_drop()
                continue
            # Payload stays source-sized. Harmonic projection happens on delivery.
            stamped_req = EmissionRequest(
                source_socket=request.source_socket,
                destination_module=request.destination_module,
                destination_socket=request.destination_socket,
                payload=request.payload,
                delay=max(1, request.delay),
            )
            try:
                signal = self.stamp(
                    module,
                    stamped_req,
                    tick + stamped_req.delay,
                    causal_activation_id=causal_activation_id,
                )
                self.scheduler.enqueue(signal)
                self.resources.mark_signal()
                self.traces.record(
                    tick,
                    "signal",
                    src=module.name,
                    dest=request.destination_module,
                    dest_socket=request.destination_socket,
                    payload_hash=tensor_hex(signal.payload),
                    id=signal.id,
                    causal_activation_id=causal_activation_id,
                )
            except (PermissionDenied, ProtectedViolation, NumericalSafetyError, ResourceLimit):
                self.resources.mark_drop()

    def _maybe_emit_telemetry(self) -> None:
        if self.config.telemetry_period <= 0:
            return
        if self.clock % self.config.telemetry_period != 0:
            return
        vec = self.snapshot_telemetry().as_vector(self.device, self.dtype)
        # Broadcast deterministic facts only. Never wall-clock CPU or OS memory.
        for dest_id in sorted(self.sockets.subscribers.get(KERNEL_TELEMETRY, set())):
            module = self.registry.get(dest_id)
            padded = torch.zeros(module.n_points, device=self.device, dtype=self.dtype)
            n = min(vec.numel(), module.n_points)
            padded[:n] = vec[:n]
            self.inject_external(KERNEL_TELEMETRY, padded, destination=dest_id)
        for dest_id in sorted(self.sockets.subscribers.get(KERNEL_RESOURCES, set())):
            module = self.registry.get(dest_id)
            padded = torch.zeros(module.n_points, device=self.device, dtype=self.dtype)
            n = min(vec.numel(), module.n_points)
            padded[:n] = vec[:n]
            self.inject_external(KERNEL_RESOURCES, padded, destination=dest_id)

    def snapshot_telemetry(self) -> DeterministicTelemetry:
        return self.resources.telemetry(
            tick=self.clock,
            queue_depth=self.scheduler.depth,
            module_count=len(self.registry),
            parameter_count=self.registry.parameter_count(),
            connection_count=len(self.connections),
        )

    def snapshot_diagnostics(self) -> ExternalDiagnostics:
        return self.resources.diagnostics(memory_bytes=self.registry.memory_bytes())

    def snapshot_resources(self) -> DeterministicTelemetry:
        """Deterministic facts only. Wall-clock lives in snapshot_diagnostics()."""
        return self.snapshot_telemetry()

    def save(self, path) -> None:
        from kernel.persistence import dump_kernel

        dump_kernel(self, path)

    def load(self, path) -> None:
        from kernel.persistence import load_into_kernel

        load_into_kernel(self, path)
