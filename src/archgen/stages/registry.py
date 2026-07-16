"""Stable metadata registry for the five paper stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final


class StageId(StrEnum):
    ARCHITECTURE_RECOVERY = "architecture_recovery"
    MODULE_INDEXING = "module_indexing"
    COARSE_RETRIEVAL = "coarse_retrieval"
    FINE_RETRIEVAL = "fine_retrieval"
    CODE_GENERATION = "code_generation"


@dataclass(frozen=True, slots=True)
class StageDefinition:
    order: int
    stage_id: StageId
    display_name: str
    package: str
    input_contract: str
    output_contract: str


STAGE_DEFINITIONS: Final[tuple[StageDefinition, ...]] = (
    StageDefinition(
        1,
        StageId.ARCHITECTURE_RECOVERY,
        "Architecture Recovery",
        "archgen.stages.step1_architecture_recovery",
        "safe repository paths, relations, skeletons and callbacks",
        "ArchitectureRecoveryOutput",
    ),
    StageDefinition(
        2,
        StageId.MODULE_INDEXING,
        "Module Index",
        "archgen.stages.step2_module_indexing",
        "ArchitectureRecoveryOutput",
        "ModuleIndexOutput",
    ),
    StageDefinition(
        3,
        StageId.COARSE_RETRIEVAL,
        "Coarse Retrieval",
        "archgen.stages.step3_coarse_retrieval",
        "CompletionTask and ModuleIndexBundle",
        "CandidateScope",
    ),
    StageDefinition(
        4,
        StageId.FINE_RETRIEVAL,
        "Fine Retrieval",
        "archgen.stages.step4_fine_retrieval",
        "CompletionTask, task-visible repository and CandidateScope",
        "EvidenceFragment sequence",
    ),
    StageDefinition(
        5,
        StageId.CODE_GENERATION,
        "Code Generation",
        "archgen.stages.step5_code_generation",
        "CompletionTask, CandidateScope and EvidenceFragment sequence",
        "Prediction",
    ),
)

STAGE_REGISTRY: Final = MappingProxyType(
    {definition.stage_id: definition for definition in STAGE_DEFINITIONS}
)


def stage_definition(stage_id: StageId | str) -> StageDefinition:
    """Return one registered stage or reject an unknown identifier."""

    return STAGE_REGISTRY[StageId(stage_id)]


__all__ = [
    "STAGE_DEFINITIONS",
    "STAGE_REGISTRY",
    "StageDefinition",
    "StageId",
    "stage_definition",
]
