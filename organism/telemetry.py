"""Internal telemetry socket contents.

Currently-active modules, recent signal traffic, resource consumption,
module graph, recent structural changes, external interaction state.

One learnable sphere (Meta-0) may listen. We do not name it Self.
"""

from __future__ import annotations

from typing import Any, Dict, List

from kernel.kernel import Kernel


def graph_summary(kernel: Kernel) -> Dict[str, Any]:
    modules = []
    for module in kernel.registry:
        modules.append(
            {
                "id": module.id,
                "name": module.name,
                "n": module.n_points,
                "field": module.field.value,
                "protected": module.protected,
                "activity": module.activity(),
            }
        )
    edges = [
        {
            "src": c.source_id,
            "dst": c.dest_id,
            "w": c.weight,
            "r": c.fan_ratio,
            "frozen": c.frozen,
        }
        for c in kernel.connections
    ]
    return {"modules": modules, "edges": edges}


def recent_structural(kernel: Kernel, last: int = 16) -> List[str]:
    events = [e for e in kernel.traces.events if e.kind in {"workbench", "create", "retire", "connect", "disconnect"}]
    out = []
    for event in events[-last:]:
        out.append(f"t={event.tick} {event.kind} {event.data}")
    return out
