from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from archgen.cli import _set_parameter, _validate_sweep
from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        dataset=DatasetConfig(language="python", task_file="tasks.jsonl", expected_tasks=1),
        methods=(MethodSpec(name="hcp_archgen", profile="upstream", fidelity="upstream"),),
    )


def test_sweep_parameter_updates_are_revalidated() -> None:
    assert _set_parameter(_config(), "coarse.lambda", 0.7).coarse.lambda_ == 0.7
    assert _set_parameter(_config(), "coarse.budget", "auto").coarse.budget == "auto"
    for parameter, value in (("coarse.lambda", math.nan), ("coarse.budget", 6)):
        with pytest.raises(ValidationError):
            _set_parameter(_config(), parameter, value)


def test_locked_sweep_matrix_and_fixed_control_are_enforced() -> None:
    _validate_sweep(
        {
            "method": "hcp_archgen",
            "parameter": "coarse.lambda",
            "values": [index / 10 for index in range(11)],
            "fixed": {"coarse.budget": "auto"},
        }
    )
    _validate_sweep(
        {
            "method": "hcp_archgen",
            "parameter": "coarse.budget",
            "values": [0, 1, 2, 3, 4, 5, "auto"],
            "fixed": {"coarse.lambda": 0.5},
        }
    )
    with pytest.raises(ValueError, match="lambda sweep"):
        _validate_sweep(
            {
                "method": "hcp_archgen",
                "parameter": "coarse.lambda",
                "values": [0.0, 1.0],
                "fixed": {"coarse.budget": "auto"},
            }
        )
