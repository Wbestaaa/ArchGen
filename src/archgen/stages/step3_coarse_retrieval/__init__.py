"""Stage 3 — Coarse Retrieval."""

from ...coarse import CoarseConfig
from ...types import CandidateScope
from .service import run_coarse_retrieval, select_related_modules

__all__ = [
    "CandidateScope",
    "CoarseConfig",
    "run_coarse_retrieval",
    "select_related_modules",
]
