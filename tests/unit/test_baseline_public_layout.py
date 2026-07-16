from __future__ import annotations

from archgen.baselines import (
    METHOD_ORDER,
    HCPArchGenMethod,
    HCPMethod,
    InferComArchGenMethod,
    InferComMethod,
    InFileOnlyMethod,
    RandomAllMethod,
    ReACCArchGenMethod,
    ReACCMethod,
    ZeroShotMethod,
)
from archgen.methods import METHOD_ORDER as COMPATIBILITY_METHOD_ORDER


def test_public_baseline_package_preserves_the_locked_nine_method_order() -> None:
    assert METHOD_ORDER is COMPATIBILITY_METHOD_ORDER
    assert tuple(
        method.name
        for method in (
            ZeroShotMethod,
            InFileOnlyMethod,
            RandomAllMethod,
            ReACCMethod,
            InferComMethod,
            HCPMethod,
            ReACCArchGenMethod,
            InferComArchGenMethod,
            HCPArchGenMethod,
        )
    ) == METHOD_ORDER
