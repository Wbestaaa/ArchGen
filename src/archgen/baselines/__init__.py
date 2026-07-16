"""Discoverable public entry points for the six baselines and ArchGen variants.

The historical ``archgen.methods`` module remains import-compatible.  New
application code can use this package to navigate baseline families without
mixing them with stage or runner internals.
"""

from .hcp import HCPArchGenMethod, HCPMethod
from .infercom import InferComArchGenMethod, InferComMethod
from .reacc import ReACCArchGenMethod, ReACCMethod
from .registry import METHOD_ORDER, METHOD_SLUG_TO_NAME, build_method_registry, get_method
from .simple import InFileOnlyMethod, RandomAllMethod, ZeroShotMethod

__all__ = [
    "HCPArchGenMethod",
    "HCPMethod",
    "InFileOnlyMethod",
    "InferComArchGenMethod",
    "InferComMethod",
    "METHOD_ORDER",
    "METHOD_SLUG_TO_NAME",
    "RandomAllMethod",
    "ReACCArchGenMethod",
    "ReACCMethod",
    "ZeroShotMethod",
    "build_method_registry",
    "get_method",
]
