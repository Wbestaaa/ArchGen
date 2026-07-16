"""Typed, evaluator-free contracts between the five ArchGen stages.

Stage services exchange only method-visible architectural domain objects.  The
evaluator-owned label deliberately has no place in this module or in any stage
service signature.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from ..recovery import RecoveredArchitecture
from ..types import ModuleRecord

FileSummarizer = Callable[[str, str], str]
ModuleSummarizer = Callable[[str], str]
EmbedOne = Callable[[str], Sequence[float]]
TokenCounter = Callable[[str], int]


@dataclass(frozen=True, slots=True)
class ArchitectureRecoveryOutput:
    """Leakage-safe output of Stage 1.

    File responsibilities and skeletons contain no content-derived entry for an
    opaque benchmark target.  The recovered graph may still contain that target
    as a path-only node.
    """

    architecture: RecoveredArchitecture
    skeletons: Mapping[str, str]
    file_responsibilities: Mapping[str, str]
    opaque_paths: frozenset[str]

    def __post_init__(self) -> None:
        known_files = {str(node) for node in self.architecture.fusion.graph.nodes}
        opaque_paths = frozenset(str(path) for path in self.opaque_paths)
        if not opaque_paths.issubset(known_files):
            raise ValueError("Stage 1 output contains opaque paths outside the recovered graph")
        skeletons = {str(path): str(value) for path, value in self.skeletons.items()}
        responsibilities = {
            str(path): str(value) for path, value in self.file_responsibilities.items()
        }
        if not set(skeletons).issubset(known_files):
            raise ValueError("Stage 1 output contains skeletons for unknown files")
        if not set(responsibilities).issubset(known_files):
            raise ValueError("Stage 1 output contains responsibilities for unknown files")
        if opaque_paths.intersection(responsibilities):
            raise ValueError("opaque paths cannot have file-responsibility summaries")
        object.__setattr__(self, "skeletons", MappingProxyType(skeletons))
        object.__setattr__(self, "file_responsibilities", MappingProxyType(responsibilities))
        object.__setattr__(self, "opaque_paths", opaque_paths)


@dataclass(frozen=True, slots=True)
class ModuleIndexOutput:
    """Stage 2 module index together with its exact Stage 1 provenance."""

    recovery: ArchitectureRecoveryOutput
    modules: tuple[ModuleRecord, ...]

    def __post_init__(self) -> None:
        modules = tuple(self.modules)
        expected_ids = set(self.recovery.architecture.module_members)
        observed_ids = {module.module_id for module in modules}
        if len(observed_ids) != len(modules):
            raise ValueError("Stage 2 output contains duplicate module IDs")
        if observed_ids != expected_ids:
            raise ValueError("Stage 2 output must index every recovered module exactly once")
        object.__setattr__(self, "modules", modules)

    @property
    def architecture(self) -> RecoveredArchitecture:
        return self.recovery.architecture

    @property
    def skeletons(self) -> Mapping[str, str]:
        return self.recovery.skeletons

    @property
    def file_responsibilities(self) -> Mapping[str, str]:
        return self.recovery.file_responsibilities

    @property
    def opaque_paths(self) -> frozenset[str]:
        return self.recovery.opaque_paths


@runtime_checkable
class ModuleIndexBundle(Protocol):
    """Structural view accepted by Stage 3.

    Both :class:`ModuleIndexOutput` and the historical
    ``archgen.pipeline.ArchitectureBundle`` satisfy this protocol.
    """

    @property
    def architecture(self) -> RecoveredArchitecture: ...

    @property
    def modules(self) -> tuple[ModuleRecord, ...]: ...

    @property
    def skeletons(self) -> Mapping[str, str]: ...

    @property
    def file_responsibilities(self) -> Mapping[str, str]: ...

    @property
    def opaque_paths(self) -> frozenset[str]: ...


__all__ = [
    "ArchitectureRecoveryOutput",
    "EmbedOne",
    "FileSummarizer",
    "ModuleIndexBundle",
    "ModuleIndexOutput",
    "ModuleSummarizer",
    "TokenCounter",
]
