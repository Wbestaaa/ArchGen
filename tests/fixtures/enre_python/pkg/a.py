from .b import VALUE as SHARED_VALUE

GLOBAL_LIMIT: int = 3


class Formatter:
    label: str = "fixture-label"

    def render(self, value: str, *, upper: bool = False) -> str:
        self.runtime_label: str = value
        body_canary = "PYTHON_METHOD_BODY_MUST_NOT_APPEAR"
        return value.upper() if upper else f"{self.label}:{value}:{body_canary}"


def value(prefix: str = "item", count: int = 1) -> str:
    body_canary = "PYTHON_FUNCTION_BODY_MUST_NOT_APPEAR"
    return f"{prefix}:{SHARED_VALUE}:{count}:{body_canary}"
