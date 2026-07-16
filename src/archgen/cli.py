"""Command-line entry points for validation, dry-run, experiments and reports."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .config import ExperimentConfig, load_config
from .reporting import generate_reports
from .runner import ExperimentRunner, RunOptions, estimate_experiment, validate_experiment
from .stages import STAGE_DEFINITIONS


def _task_ids(values: list[str] | None) -> tuple[str, ...]:
    result: list[str] = []
    for value in values or ():
        result.extend(item.strip() for item in value.split(",") if item.strip())
    return tuple(result)


def _options(args: argparse.Namespace) -> RunOptions:
    return RunOptions(
        task_ids=_task_ids(getattr(args, "task_ids", None)),
        limit=getattr(args, "limit", None),
        resume=getattr(args, "resume", False),
        run_id=getattr(args, "run_id", None),
        output_dir=getattr(args, "output_dir", None),
        no_api=getattr(args, "no_api", None),
        dry_run=getattr(args, "dry_run", None),
        seed=getattr(args, "seed", None),
        workers=getattr(args, "workers", None),
        max_cost_usd=getattr(args, "max_cost", None),
        validation_only=getattr(args, "validate_only", False),
    )


def _override_task_file(config: ExperimentConfig, task_file: str | None) -> ExperimentConfig:
    if not task_file:
        return config
    payload = config.model_dump(mode="python", by_alias=True)
    payload["dataset"]["task_file"] = task_file
    return ExperimentConfig.model_validate(payload)


def _run(args: argparse.Namespace, project_root: Path) -> int:
    config = _override_task_file(load_config(args.config), args.tasks)
    options = _options(args)
    validation = validate_experiment(config, project_root=project_root, options=options)
    if args.validate_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if validation["valid"] else 2
    if args.dry_run or config.runtime.dry_run:
        estimate = estimate_experiment(config, project_root=project_root, options=options)
        estimate["validation"] = {
            "valid": validation["valid"],
            "errors": validation["errors"],
            "warnings": validation["warnings"],
            "missing_repository_count": len(validation["missing_repositories"]),
        }
        print(json.dumps(estimate, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if validation["valid"] else 2
    runner = ExperimentRunner(config, project_root=project_root, options=options)
    run_root = runner.run()
    print(run_root)
    return 0


def _set_parameter(config: ExperimentConfig, parameter: str, value: Any) -> ExperimentConfig:
    payload = config.model_dump(mode="python", by_alias=True)
    if parameter == "coarse.lambda":
        payload["coarse"]["lambda"] = float(value)
    elif parameter == "coarse.budget":
        payload["coarse"]["budget"] = "auto" if str(value).lower() == "auto" else int(value)
    else:
        raise ValueError(f"unsupported sweep parameter: {parameter}")
    return ExperimentConfig.model_validate(payload)


def _validate_sweep(raw: Mapping[str, Any]) -> None:
    parameter = str(raw.get("parameter", ""))
    values = list(raw.get("values", ()))
    fixed = raw.get("fixed", {})
    if not isinstance(fixed, Mapping):
        raise ValueError("ablation fixed controls must be a mapping")
    if str(raw.get("method", "")) != "hcp_archgen":
        raise ValueError("locked ablations target hcp_archgen")
    if parameter == "coarse.lambda":
        expected = [index / 10 for index in range(11)]
        if [float(value) for value in values] != expected or str(fixed.get("coarse.budget", "")).lower() != "auto":
            raise ValueError("lambda sweep requires 0.0..1.0/0.1 with fixed coarse.budget=auto")
    elif parameter == "coarse.budget":
        normalized = ["auto" if str(value).lower() == "auto" else int(value) for value in values]
        if normalized != [0, 1, 2, 3, 4, 5, "auto"] or float(fixed.get("coarse.lambda", -1)) != 0.5:
            raise ValueError("K sweep requires 0..5+auto with fixed coarse.lambda=0.5")
    else:
        raise ValueError(f"unsupported sweep parameter: {parameter}")


def _sweep(args: argparse.Namespace, project_root: Path) -> int:
    sweep_path = Path(args.config)
    raw = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("kind") != "sweep":
        raise ValueError("ablation config must have kind: sweep")
    _validate_sweep(raw)
    method_name = str(raw["method"])
    parameter = str(raw["parameter"])
    outputs: list[dict[str, Any]] = []
    for base_value in raw.get("base_configs", []):
        base_path = (sweep_path.parent / str(base_value)).resolve()
        base = load_config(base_path)
        matching = tuple(method for method in base.methods if method.name == method_name)
        if len(matching) != 1:
            raise ValueError(f"base config must contain exactly one {method_name} method")
        base_payload = base.model_dump(mode="python", by_alias=True)
        base_payload["methods"] = [method.model_dump(mode="python") for method in matching]
        base = ExperimentConfig.model_validate(base_payload)
        for fixed_parameter, fixed_value in raw.get("fixed", {}).items():
            base = _set_parameter(base, str(fixed_parameter), fixed_value)
        for value in raw.get("values", []):
            config = _set_parameter(base, parameter, value)
            config_payload = config.model_dump(mode="python", by_alias=True)
            config_payload["experiment_name"] = f"{raw.get('name', 'sweep')}-{config.dataset.language}-{value}"
            config = ExperimentConfig.model_validate(config_payload)
            options = _options(args)
            if not args.execute:
                estimate = estimate_experiment(config, project_root=project_root, options=options)
                outputs.append(
                    {
                        "base_config": str(base_path),
                        "value": value,
                        "estimate": estimate,
                    }
                )
            else:
                run_root = ExperimentRunner(config, project_root=project_root, options=options).run()
                outputs.append({"base_config": str(base_path), "value": value, "run_root": str(run_root)})
    print(json.dumps(outputs, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _report(args: argparse.Namespace, project_root: Path) -> int:
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = project_root / output
    generated = generate_reports(args.runs, output, plots=args.plots, profile=args.profile)
    print(json.dumps([str(path) for path in generated.values()], ensure_ascii=False, indent=2))
    return 0


def _stages(args: argparse.Namespace) -> int:
    """Show the canonical five-stage ownership and hand-off contracts."""

    payload = [
        {
            "order": definition.order,
            "stage_id": definition.stage_id.value,
            "display_name": definition.display_name,
            "package": definition.package,
            "input": definition.input_contract,
            "output": definition.output_contract,
        }
        for definition in STAGE_DEFINITIONS
    ]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for row in payload:
        print(
            f"{row['order']}. {row['display_name']} [{row['stage_id']}]\n"
            f"   package: {row['package']}\n"
            f"   {row['input']} -> {row['output']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="archgen")
    parser.add_argument(
        "--project-root",
        default=str(Path.cwd()),
        help="repository root (defaults to the current directory)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="validate, estimate or execute one experiment config")
    run.add_argument("--config", required=True)
    run.add_argument("-t", "--tasks", help="override the task JSONL from the config")
    run.add_argument("-w", "--workers", type=int)
    run.add_argument("--dry-run", action="store_true", default=None)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--run-id")
    run.add_argument("--seed", type=int)
    run.add_argument("--output-dir")
    run.add_argument("--no-api", action="store_true", default=None)
    run.add_argument("--validate-only", action="store_true")
    run.add_argument("--task-ids", nargs="+")
    run.add_argument("--limit", type=int, help="smoke-only task limit")
    run.add_argument("--max-cost", type=float)

    sweep = subparsers.add_parser("sweep", help="estimate or run a locked ablation matrix")
    sweep.add_argument("--config", required=True)
    sweep.add_argument("--execute", action="store_true", help="execute; without this flag only dry-run estimates")
    sweep.add_argument("-w", "--workers", type=int)
    sweep.add_argument("--seed", type=int)
    sweep.add_argument("--output-dir")
    sweep.add_argument("--no-api", action="store_true", default=None)
    sweep.add_argument("--task-ids", nargs="+")
    sweep.add_argument("--limit", type=int)
    sweep.add_argument("--max-cost", type=float)

    report = subparsers.add_parser("report", help="generate tables and ablation plots from run manifests")
    report.add_argument("--runs", nargs="+", required=True)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--plots", action="store_true")
    report.add_argument(
        "--profile",
        choices=("formal-main", "formal-ablation", "diagnostic"),
        default="formal-main",
        help="scientific admission policy; diagnostic explicitly permits smoke/subset manifests",
    )

    stages = subparsers.add_parser("stages", help="show the canonical five-stage package map")
    stages.add_argument("--json", action="store_true", help="emit the stage registry as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    project_root = Path(args.project_root).resolve()
    try:
        if args.command == "run":
            return _run(args, project_root)
        if args.command == "sweep":
            return _sweep(args, project_root)
        if args.command == "report":
            return _report(args, project_root)
        if args.command == "stages":
            return _stages(args)
        parser.error(f"unknown command {args.command}")
    except Exception as exc:
        # Never print provider exception messages: they can echo request headers.
        print(f"archgen: {type(exc).__name__}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
