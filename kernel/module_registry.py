"""Module identity and lookup. IDs are monotonic and never reused."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

from kernel.errors import IsolationError, ResourceLimit
from kernel.permissions import Field
from kernel.signal import KERNEL_MODULE_ID
from substrate.module import Module


class ModuleRegistry:
    def __init__(self, max_modules: int = 64) -> None:
        self.max_modules = max_modules
        self._modules: Dict[int, Module] = {}
        self._next_id = KERNEL_MODULE_ID + 1

    def __contains__(self, module_id: int) -> bool:
        return module_id in self._modules

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def allocate_id(self) -> int:
        if len(self._modules) >= self.max_modules:
            raise ResourceLimit(f"module cap {self.max_modules} reached")
        mid = self._next_id
        self._next_id += 1
        return mid

    def register(self, module: Module) -> Module:
        if len(self._modules) >= self.max_modules:
            raise ResourceLimit(f"module cap {self.max_modules} reached")
        if module.id in self._modules:
            raise IsolationError(f"duplicate module id {module.id}")
        if module.id >= self._next_id:
            self._next_id = module.id + 1
        self._modules[module.id] = module
        return module

    def get(self, module_id: int) -> Module:
        try:
            return self._modules[module_id]
        except KeyError as exc:
            raise IsolationError(f"no module {module_id}") from exc

    def find(self, name: str) -> Optional[Module]:
        for module in self._modules.values():
            if module.name == name:
                return module
        return None

    def require(self, name: str) -> Module:
        module = self.find(name)
        if module is None:
            raise IsolationError(f"no module named {name!r}")
        return module

    def drop(self, module_id: int) -> Module:
        module = self.get(module_id)
        del self._modules[module_id]
        return module

    def by_field(self, field: Field) -> List[Module]:
        return [m for m in self._modules.values() if m.field is field]

    def ids(self) -> List[int]:
        return sorted(self._modules.keys())

    def parameter_count(self) -> int:
        return sum(m.parameter_count() for m in self._modules.values())

    def memory_bytes(self) -> int:
        return sum(m.memory_bytes() for m in self._modules.values())
