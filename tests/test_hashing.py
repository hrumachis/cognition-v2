from __future__ import annotations

import torch

from storage.hashing import tensor_hex


def test_payload_sum_collision_is_not_a_hash_collision():
    a = torch.tensor([1.0, 0.0, -1.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    assert float(a.sum()) == float(b.sum())
    assert tensor_hex(a) != tensor_hex(b)
