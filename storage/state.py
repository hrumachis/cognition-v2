"""Serializable organism state (metadata only; tensors live in snapshots)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ConnectionState:
    id: int
    source_id: int
    dest_id: int
    source_socket: str
    dest_socket: str
    source_n: int
    dest_n: int
    weights: List[float]
    fan_ratio: int
    topology: str
    frozen: bool
    weights_learnable: bool = False


@dataclass
class ModuleState:
    id: int
    name: str
    kind: str
    n_points: int
    field: str
    origin: str
    protected: bool
    anchor: bool
    frozen: bool
    emit_sockets: List[str]
    subscribe_sockets: List[str]
    sockets: List[str]
    program_hex: Optional[str] = None


@dataclass
class SignalState:
    id: int
    source_module: int
    source_socket: str
    destination_module: int
    destination_socket: str
    payload: List[float]
    timestamp: int
    causal_activation_id: Optional[int]


@dataclass
class OrganismState:
    version: int
    clock: int
    signal_seq: int
    activation_seq: int
    next_module_id: int
    next_connection_id: int
    seed: int
    flags: Dict[str, Any]
    modules: List[ModuleState] = field(default_factory=list)
    connections: List[ConnectionState] = field(default_factory=list)
    queue: List[SignalState] = field(default_factory=list)
    resource_signal_count: int = 0
    resource_dropped: int = 0
    resource_structural: int = 0
    resource_last_input_tick: int = -1
    resource_last_output_tick: int = -1
    pending_outputs: List[List[float]] = field(default_factory=list)
    sparse_widths: List[int] = field(default_factory=list)
    sparse_index: int = 0
    sparse_choice_seq: int = 0
    substrate_revision: str = "local-sphere-v1"
    sphere_geometry: str = "fibonacci-v1"
    sphere_neighbors: int = 8
    substrate_config_hash: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)
