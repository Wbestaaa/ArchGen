"""Explicit stage boundaries for the ArchGen experiment pipeline."""

from .contracts import (
    ArchitectureRecoveryOutput,
    EmbedOne,
    FileSummarizer,
    ModuleIndexBundle,
    ModuleIndexOutput,
    ModuleSummarizer,
    TokenCounter,
)
from .registry import (
    STAGE_DEFINITIONS,
    STAGE_REGISTRY,
    StageDefinition,
    StageId,
    stage_definition,
)
from .step1_architecture_recovery import run_architecture_recovery
from .step2_module_indexing import run_module_indexing
from .step3_coarse_retrieval import run_coarse_retrieval, select_related_modules
from .step4_fine_retrieval import run_fine_retrieval
from .step5_code_generation import construct_prompt, run_code_generation

__all__ = [
    "ArchitectureRecoveryOutput",
    "EmbedOne",
    "FileSummarizer",
    "ModuleIndexBundle",
    "ModuleIndexOutput",
    "ModuleSummarizer",
    "STAGE_DEFINITIONS",
    "STAGE_REGISTRY",
    "StageDefinition",
    "StageId",
    "TokenCounter",
    "construct_prompt",
    "run_architecture_recovery",
    "run_code_generation",
    "run_coarse_retrieval",
    "run_fine_retrieval",
    "run_module_indexing",
    "select_related_modules",
    "stage_definition",
]
