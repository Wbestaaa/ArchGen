from __future__ import annotations

from collections.abc import Mapping, Sequence
from inspect import signature
from pathlib import Path
from typing import Any, get_type_hints

import archgen.runner as runner_module
from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig, StaticAnalysisConfig
from archgen.datasets import benchmark_targets, load_crosscodeeval
from archgen.models import DeterministicEmbedder, MockCodeGenerator
from archgen.runner import ExperimentRunner, RunOptions
from archgen.stages.step4_fine_retrieval import run_fine_retrieval
from archgen.stages.step5_code_generation import construct_prompt, run_code_generation
from archgen.task_view import SharedSafeRepository
from archgen.timing import FINAL_GENERATION, FINE_RETRIEVAL, TOTAL_ONLINE, SpanRecorder
from archgen.types import CandidateScope, CompletionTask, EvidenceFragment, Prediction
from tests.fixtures.mini_repositories import create_mini_project


class _Repository:
    root = Path(".")

    def paths(self) -> tuple[str, ...]:
        return ("pkg/context.py",)

    def read_text(self, path: str) -> str:
        assert path == "pkg/context.py"
        return "value = 1\n"


class _Method:
    name = "contract-method"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def prepare_repository(self, repository: Any) -> None:
        del repository

    def build_index(self, repository: Any) -> None:
        del repository

    def retrieve(
        self,
        task: CompletionTask,
        repository: Any,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        del task, repository, scope
        self.calls.append("retrieve")
        return [
            EvidenceFragment("pkg/context.py", "first", score=2.0),
            EvidenceFragment("pkg/context.py", "second", score=1.0),
        ]

    def construct_prompt(
        self,
        task: CompletionTask,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None = None,
    ) -> str:
        del scope
        self.calls.append("construct_prompt")
        return f"{task.prefix}|{'/'.join(fragment.content for fragment in evidence)}"

    def generate(
        self,
        task: CompletionTask,
        prompt: str,
        evidence: Sequence[EvidenceFragment],
    ) -> Prediction:
        self.calls.append("generate")
        return Prediction(
            task_id=task.task_id,
            method=self.name,
            text="result",
            prompt=prompt,
            evidence=tuple(evidence),
        )

    def evaluate(self, prediction: Prediction, evaluator: Any) -> Mapping[str, float]:
        del prediction, evaluator
        return {}


def _task() -> CompletionTask:
    return CompletionTask(
        task_id="task-stage-contract",
        repository="repository",
        language="python",
        file_path="pkg/target.py",
        prefix="return ",
        cursor_prefix="return ",
    )


def test_stage4_and_stage5_public_contracts_are_label_free_and_separate() -> None:
    assert tuple(signature(run_fine_retrieval).parameters) == ("task", "repository", "scope", "method")
    assert tuple(signature(construct_prompt).parameters) == ("task", "evidence", "scope", "method")
    assert tuple(signature(run_code_generation).parameters) == ("task", "prompt", "evidence", "method")
    for function in (run_fine_retrieval, construct_prompt, run_code_generation):
        assert "EvaluationLabel" not in repr(get_type_hints(function))

    task = _task()
    method = _Method()
    evidence = run_fine_retrieval(task, _Repository(), None, method)
    assert isinstance(evidence, tuple)
    assert tuple(fragment.content for fragment in evidence) == ("first", "second")
    assert method.calls == ["retrieve"]

    prompt = construct_prompt(task, evidence, None, method)
    assert prompt == "return |first/second"
    assert method.calls == ["retrieve", "construct_prompt"]

    prediction = run_code_generation(task, prompt, evidence, method)
    assert prediction == Prediction(
        task_id=task.task_id,
        method=method.name,
        text="result",
        prompt=prompt,
        evidence=evidence,
    )
    assert method.calls == ["retrieve", "construct_prompt", "generate"]


def test_runner_delegates_stage4_and_stage5_without_changing_span_order(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    project = create_mini_project(tmp_path, "python")
    spec = MethodSpec(
        name="zero_shot",
        profile="task_original_prefix",
        fidelity="native",
        retrieval_top_k=0,
    )
    config = ExperimentConfig(
        experiment_name="stage-service-runner-test",
        dataset=DatasetConfig(
            language="python",
            task_file=project.task_file.relative_to(tmp_path).as_posix(),
            repositories_root=(tmp_path / "data/repositories").relative_to(tmp_path).as_posix(),
            expected_tasks=1,
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=(spec,),
        runtime=RuntimeConfig(no_api=True, max_cost_usd=0.0),
    )
    runner = ExperimentRunner(config, project_root=tmp_path, options=RunOptions(no_api=True))
    records = load_crosscodeeval(project.task_file, language="python")
    targets = benchmark_targets(records)
    base = SharedSafeRepository(
        project.repository_root,
        repository=project.repository_name,
        language="python",
        opaque_paths=targets[project.repository_name],
    )

    calls: list[str] = []
    original_retrieve = runner_module.run_fine_retrieval
    original_construct = runner_module.construct_prompt
    original_generate = runner_module.run_code_generation

    def recording_retrieve(*args: Any, **kwargs: Any) -> tuple[EvidenceFragment, ...]:
        calls.append("fine")
        return original_retrieve(*args, **kwargs)

    def recording_construct(*args: Any, **kwargs: Any) -> str:
        calls.append("prompt")
        return original_construct(*args, **kwargs)

    def recording_generate(*args: Any, **kwargs: Any) -> Prediction:
        calls.append("generate")
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(runner_module, "run_fine_retrieval", recording_retrieve)
    monkeypatch.setattr(runner_module, "construct_prompt", recording_construct)
    monkeypatch.setattr(runner_module, "run_code_generation", recording_generate)

    recorder = SpanRecorder(strict_names=True)
    state = runner._run_task(
        records[0],
        spec,
        base,
        None,
        MockCodeGenerator("python"),
        None,
        DeterministicEmbedder(),
        recorder,
        {},
        {},
    )

    assert state["status"] == "success"
    assert calls == ["fine", "prompt", "generate"]
    measured = [event.name for event in recorder.events if not event.warmup]
    assert measured.index(FINE_RETRIEVAL) < measured.index(FINAL_GENERATION)
    assert measured.count(TOTAL_ONLINE) == 1
