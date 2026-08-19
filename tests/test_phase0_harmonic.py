from __future__ import annotations

import pytest
import torch

from kernel.errors import HarmonicViolation
from substrate.connections import clip_weight, harmonic_project, harmonic_ratio


def test_integer_ratios_legal():
    assert harmonic_ratio(100, 100) == 1
    assert harmonic_ratio(100, 200) == 2
    assert harmonic_ratio(100, 500) == 5
    assert harmonic_ratio(100, 1000) == 10
    assert harmonic_ratio(200, 100) == 2


def test_non_integer_ratio_rejected():
    with pytest.raises(HarmonicViolation):
        harmonic_ratio(100, 350)


def test_ratio_above_ten_rejected():
    with pytest.raises(HarmonicViolation):
        harmonic_ratio(100, 1100)


def test_fan_up_repeats_each_source_point():
    src = torch.tensor([0.0, 1.0, 2.0, 3.0])
    out = harmonic_project(src, 4, 8, 1.0)
    assert torch.equal(out, torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))


def test_fan_down_averages_each_block():
    src = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    out = harmonic_project(src, 8, 4, 1.0)
    assert torch.allclose(out, torch.tensor([0.5, 2.5, 4.5, 6.5]))


def test_equal_size_is_pointwise_scale():
    src = torch.tensor([0.2, -0.4, 0.6])
    out = harmonic_project(src, 3, 3, -0.5)
    assert torch.allclose(out, src * -0.5)


def test_weight_clipped_to_unit_interval():
    assert clip_weight(2.5) == 1.0
    assert clip_weight(-4.0) == -1.0


def test_signed_weight_does_not_flip_direction():
    src = torch.ones(4)
    excitatory = harmonic_project(src, 4, 8, 0.5)
    inhibitory = harmonic_project(src, 4, 8, -0.5)
    assert torch.allclose(inhibitory, -excitatory)


def test_per_line_weights_equal_size():
    src = torch.tensor([1.0, -2.0, 0.5])
    w = torch.tensor([0.5, -1.0, 0.25])
    out = harmonic_project(src, 3, 3, w)
    assert torch.allclose(out, src * w)


def test_per_line_weights_fan_up():
    src = torch.tensor([1.0, 2.0])
    w = torch.tensor([0.5, -0.5, 1.0, 0.0])
    out = harmonic_project(src, 2, 4, w)
    assert torch.allclose(out, torch.tensor([0.5, -0.5, 2.0, 0.0]))


def test_per_line_weights_fan_down():
    src = torch.tensor([1.0, 3.0, 5.0, 7.0])
    w = torch.tensor([1.0, 0.0, 1.0, 0.0])
    out = harmonic_project(src, 4, 2, w)
    assert torch.allclose(out, torch.tensor([0.5, 2.5]))
