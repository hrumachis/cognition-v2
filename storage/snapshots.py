"""Checkpoint files: metadata JSON + tensor archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from storage.state import OrganismState


def write_snapshot(path: Path, state: OrganismState, tensors: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state": state.as_dict(), "tensors": tensors}
    torch.save(payload, path)


def read_snapshot(path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    return payload["state"], payload["tensors"]
