from __future__ import annotations

from pathlib import Path

from kernel.kernel import Kernel
from organism import Organism
from organism.config import tiny_config


FORBIDDEN_KERNEL_ATTRS = ("reward", "utility", "goal", "emotion", "reason")

FORBIDDEN_PACKAGES = ("logic", "memory", "strategy", "world_model")


def test_kernel_exposes_no_goal_api():
    org = Organism(tiny_config(0))
    for name in FORBIDDEN_KERNEL_ATTRS:
        assert not hasattr(org.kernel, name)
        assert not hasattr(Kernel, name)


def test_project_layout_has_no_faculty_packages():
    root = Path(__file__).resolve().parents[1]
    for name in FORBIDDEN_PACKAGES:
        assert not (root / name).exists()


def test_kernel_source_has_no_utility_accumulator():
    root = Path(__file__).resolve().parents[1] / "kernel"
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
    assert "utility +=" not in text
    assert "model objective" not in text.lower()


def test_input_and_output_are_anchors(organism: Organism):
    assert organism.input_module.anchor
    assert organism.output_module.anchor
    from kernel.errors import PermissionDenied

    try:
        organism.kernel.retire(organism.input_module.id)
        raise AssertionError("input should not be retireable")
    except PermissionDenied:
        pass
