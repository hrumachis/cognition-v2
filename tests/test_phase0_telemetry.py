from __future__ import annotations

from organism.config import tiny_config
from organism import Organism


def test_telemetry_vector_has_no_wall_clock():
    org = Organism(tiny_config(0))
    org.kernel.resources.add_cpu(12.34)
    vec = org.kernel.snapshot_telemetry().as_vector(org.kernel.device, org.kernel.dtype)
    # cpu_seconds must not appear unscaled as 12.34, and the vector is tanh-compressed
    # counts. A wall-clock injection of 12.34 would survive tanh(12.34) ≈ 1.
    assert abs(float(vec[1].item())) < 0.5
    diag = org.kernel.snapshot_diagnostics()
    assert diag.cpu_seconds >= 12.34
    data = org.kernel.snapshot_telemetry().as_dict()
    assert "cpu_seconds" not in data
    assert "memory_bytes" not in data
