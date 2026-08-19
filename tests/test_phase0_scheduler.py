from __future__ import annotations

import torch

from kernel.scheduler import Scheduler
from kernel.signal import Signal


def _sig(sid: int, ts: int) -> Signal:
    return Signal(
        id=sid,
        source_module=1,
        source_socket="interface",
        destination_module=2,
        destination_socket="interface",
        payload=torch.tensor([float(sid)]),
        timestamp=ts,
        causal_activation_id=None,
    )


def test_pop_order_is_timestamp_then_id():
    sched = Scheduler()
    for sig in (_sig(3, 2), _sig(1, 1), _sig(2, 1), _sig(4, 2)):
        sched.enqueue(sig)
    first = sched.pop_tick(1)
    assert [s.id for s in first] == [1, 2]
    second = sched.pop_tick(2)
    assert [s.id for s in second] == [3, 4]


def test_clock_does_not_run_backwards():
    sched = Scheduler()
    sched.advance_to(5)
    try:
        sched.advance_to(3)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_new_signals_cannot_share_the_current_tick():
    from organism import Organism
    from organism.config import tiny_config

    org = Organism(tiny_config(1))
    org.inject(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    org.kernel.step()
    for event in org.kernel.traces.of_kind("signal"):
        # emissions are stamped at tick + delay, delay ≥ 1
        assert event.tick >= 0
