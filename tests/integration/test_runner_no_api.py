from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import all_canaries, create_mini_project  # noqa: E402

from archgen.artifacts import ArtifactStore  # noqa: E402
from archgen.config import (  # noqa: E402
    DatasetConfig,
    ExperimentConfig,
    MethodSpec,
    RuntimeConfig,
    StaticAnalysisConfig,
)
from archgen.leakage import LeakageDetected  # noqa: E402
from archgen.methods import METHOD_ORDER  # noqa: E402
from archgen.models import MockCodeGenerator  # noqa: E402
from archgen.runner import ExperimentRunner, RunOptions  # noqa: E402
from archgen.timing import (  # noqa: E402
    COARSE_OFFLINE,
    FINE_OFFLINE,
    TOTAL_OFFLINE,
    TOTAL_ONLINE,
)

METHOD_SLUGS = (
    "zero_shot",
    "infile_only",
    "random_all",
    "reacc",
    "infercom",
    "hcp",
    "reacc_archgen",
    "infercom_archgen",
    "hcp_archgen",
)


def smoke_config(project_root: Path, language: str) -> ExperimentConfig:
    project = create_mini_project(project_root, language)
    native_profiles = {
        "zero_shot": "task_original_prefix",
        "infile_only": "prefix_only",
        "random_all": "deterministic_without_replacement",
    }
    methods = tuple(
        MethodSpec(
            name=slug,
            profile=native_profiles.get(slug, "adapted"),
            fidelity=("native" if slug in {"zero_shot", "infile_only", "random_all"} else "adapted"),
            retrieval_top_k=2,
            context_tokens=2048,
        )
        for slug in METHOD_SLUGS
    )
    return ExperimentConfig(
        experiment_name=f"{language}-nine-method-smoke",
        dataset=DatasetConfig(
            language=language,
            task_file=project.task_file.relative_to(project_root).as_posix(),
            repositories_root=(project_root / "data" / "repositories").relative_to(project_root).as_posix(),
            expected_tasks=1,
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=methods,
        runtime=RuntimeConfig(
            seed=20260716,
            workers=1,
            output_dir="runs",
            no_api=True,
            dry_run=False,
            max_cost_usd=0.0,
            warmup_runs=0,
            repetitions=1,
        ),
    )


class NoApiRunnerIntegrationTests(unittest.TestCase):
    def test_python_and_java_one_task_nine_methods_write_immutable_runs(self) -> None:
        for language in ("python", "java"):
            with self.subTest(language=language), tempfile.TemporaryDirectory() as temporary:
                project_root = Path(temporary)
                config = smoke_config(project_root, language)
                loaded_task = create_task_from_config(project_root, config)
                run_id = f"{language}-nine-methods"
                runner = ExperimentRunner(
                    config,
                    project_root=project_root,
                    options=RunOptions(run_id=run_id, no_api=True),
                )
                run_root = runner.run()
                manifest_path = run_root / "run_manifest.json"
                self.assertTrue(manifest_path.is_file())
                self.assertTrue(manifest_path.with_suffix(".json.provenance.json").is_file())
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["schema_version"], "archgen.run.v1")
                self.assertEqual(manifest["status"], "complete")
                self.assertEqual(manifest["failure_count"], 0)
                self.assertEqual(manifest["language"], language)
                self.assertEqual(manifest["cost"]["committed_usd"], 0.0)
                self.assertEqual(
                    tuple(record["method"] for record in manifest["records"]),
                    METHOD_ORDER,
                )
                self.assertEqual(len(manifest["records"]), 9)

                offline_signatures: set[tuple[object, ...]] = set()
                measured_fine_methods: list[str] = []
                for record in manifest["records"]:
                    predictions_path = run_root / record["artifacts"]["predictions"]
                    failures_path = run_root / record["artifacts"]["failures"]
                    metrics_path = run_root / record["artifacts"]["metrics"]
                    timings_path = run_root / record["artifacts"]["timings"]
                    for artifact in (
                        predictions_path,
                        failures_path,
                        metrics_path,
                        timings_path,
                    ):
                        self.assertTrue(artifact.is_file(), artifact)
                        self.assertTrue(
                            artifact.with_suffix(artifact.suffix + ".provenance.json").is_file(),
                            artifact,
                        )
                    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
                    failures = json.loads(failures_path.read_text(encoding="utf-8"))
                    timing = json.loads(timings_path.read_text(encoding="utf-8"))
                    self.assertEqual(len(predictions), 1)
                    self.assertEqual(predictions[0]["status"], "success", record["method"])
                    self.assertEqual(failures, [], record["method"])
                    prediction_metadata = predictions[0]["metadata"]
                    if record["method"] == "Zero-Shot":
                        self.assertEqual(prediction_metadata["prefix_view"], "query_prefix")
                    if record["method"] == "InFile-Only":
                        self.assertEqual(prediction_metadata["prefix_view"], "cursor_prefix")
                    if record["method"] == "Random-All":
                        self.assertEqual(prediction_metadata["chunk_tokens"], 300)
                        self.assertEqual(prediction_metadata["context_token_budget"], 2048)
                    if record["method"] in {"InferCom", "InferCom+ArchGen"}:
                        self.assertEqual(prediction_metadata["channels"], {"uer": 2, "fsr": 2})
                    if record["method"] in {"HCP", "HCP+ArchGen"}:
                        self.assertEqual(prediction_metadata["top_k"], 2)
                        self.assertEqual(prediction_metadata["top_p"], 0.1)
                    serialized = json.dumps(
                        {
                            "prediction": predictions[0]["prediction"],
                            "prompt": predictions[0]["prompt"],
                            "evidence": predictions[0]["evidence"],
                        },
                        ensure_ascii=False,
                    )
                    for canary in all_canaries(loaded_task):
                        self.assertNotIn(canary, serialized, record["method"])

                    events = timing["events"]
                    offline_totals = [event for event in events if event["name"] == TOTAL_OFFLINE]
                    coarse_events = [event for event in events if event["name"] == COARSE_OFFLINE]
                    fine_events = [event for event in events if event["name"] == FINE_OFFLINE]
                    online_totals = [event for event in events if event["name"] == TOTAL_ONLINE]
                    self.assertEqual(len(offline_totals), 1, record["method"])
                    self.assertEqual(len(coarse_events), 1, record["method"])
                    self.assertEqual(len(fine_events), 1, record["method"])
                    self.assertEqual(len(online_totals), 1, record["method"])

                    offline_total = offline_totals[0]
                    fine_event = fine_events[0]
                    self.assertEqual(fine_event["metadata"]["method"], record["method"])
                    measured_fine_methods.append(fine_event["metadata"]["method"])
                    for child in (*coarse_events, fine_event):
                        self.assertEqual(child["parent_id"], offline_total["span_id"])
                        self.assertEqual(child["depth"], 1)
                        self.assertLessEqual(offline_total["start_ns"], child["start_ns"])
                        self.assertLessEqual(child["end_ns"], offline_total["end_ns"])
                    self.assertGreaterEqual(online_totals[0]["start_ns"], offline_total["end_ns"])
                    offline_signatures.add(
                        (
                            offline_total["span_id"],
                            offline_total["start_ns"],
                            offline_total["end_ns"],
                            offline_total["duration_seconds"],
                        )
                    )

                self.assertEqual(tuple(measured_fine_methods), METHOD_ORDER)
                # Every method owns an independently measured total-offline
                # span; no method inherits another method's indexing cost.
                self.assertEqual(len(offline_signatures), len(METHOD_ORDER))

                with self.assertRaises(FileExistsError):
                    ExperimentRunner(
                        config,
                        project_root=project_root,
                        options=RunOptions(
                            run_id=run_id,
                            resume=True,
                            no_api=True,
                        ),
                    ).run()

    def test_partial_resume_keeps_successful_task_timings_without_repeating_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project_root = Path(temporary)
            config = smoke_config(project_root, "python")
            task_rows = [
                json.loads(line)
                for line in (project_root / config.dataset.task_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            second = json.loads(json.dumps(task_rows[0]))
            second_task_id = "fixture-task-python-resume-2"
            second["metadata"]["task_id"] = second_task_id
            task_rows.append(second)
            (project_root / config.dataset.task_file).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in task_rows),
                encoding="utf-8",
            )
            config = config.model_copy(
                update={
                    "dataset": config.dataset.model_copy(update={"expected_tasks": 2}),
                    "methods": (config.methods[0],),
                }
            )
            first_task_id = str(task_rows[0]["metadata"]["task_id"])
            generation_calls: list[str] = []
            original_generate = MockCodeGenerator.generate

            def recording_generate(
                generator: MockCodeGenerator,
                prompt: str,
                *,
                request_metadata: dict[str, object] | None = None,
            ) -> str:
                generation_calls.append(str((request_metadata or {}).get("task_id")))
                return original_generate(generator, prompt, request_metadata=request_metadata)

            interrupted = ExperimentRunner(
                config,
                project_root=project_root,
                options=RunOptions(run_id="partial-resume", no_api=True),
            )
            original_append = interrupted._append_state

            def append_then_interrupt(path: Path, value: dict[str, object]) -> None:
                original_append(path, value)
                raise RuntimeError("simulated interruption after durable task state")

            interrupted._append_state = append_then_interrupt  # type: ignore[method-assign]
            with patch.object(MockCodeGenerator, "generate", recording_generate):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    interrupted.run()
                run_root = ExperimentRunner(
                    config,
                    project_root=project_root,
                    options=RunOptions(run_id="partial-resume", resume=True, no_api=True),
                ).run()

            self.assertEqual(generation_calls.count(first_task_id), 1)
            self.assertEqual(generation_calls.count(second_task_id), 1)
            manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
            record = manifest["records"][0]
            timing = json.loads((run_root / record["artifacts"]["timings"]).read_text(encoding="utf-8"))
            online_totals = [
                event
                for event in timing["events"]
                if event["name"] == TOTAL_ONLINE and not event["warmup"]
            ]
            self.assertEqual(len(online_totals), 2)
            self.assertEqual(
                {event["metadata"]["task_id"] for event in online_totals},
                {first_task_id, second_task_id},
            )

            state_path = run_root / Path(record["artifacts"]["metrics"]).parent / "task_records.jsonl"
            states = [json.loads(line) for line in state_path.read_text(encoding="utf-8").splitlines()]
            first_state_total = next(
                event for event in states[0]["timing_events"] if event["name"] == TOTAL_ONLINE
            )
            final_first_total = next(
                event for event in online_totals if event["metadata"]["task_id"] == first_task_id
            )
            self.assertEqual(first_state_total["start_ns"], final_first_total["start_ns"])
            self.assertEqual(first_state_total["end_ns"], final_first_total["end_ns"])

    def test_resume_repairs_crash_before_method_commit_without_repeating_task(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project_root = Path(temporary)
            full_config = smoke_config(project_root, "python")
            config = full_config.model_copy(update={"methods": (full_config.methods[0],)})
            original_write_json = ArtifactStore.write_json
            interrupted = False

            def interrupt_commit(
                store: ArtifactStore,
                relative_path: str | Path,
                value: object,
                *,
                extra_provenance: dict[str, object] | None = None,
            ) -> Path:
                nonlocal interrupted
                if Path(relative_path).name == "method_manifest.json" and not interrupted:
                    interrupted = True
                    raise RuntimeError("simulated crash before method commit")
                return original_write_json(
                    store,
                    relative_path,
                    value,
                    extra_provenance=extra_provenance,
                )

            with patch.object(ArtifactStore, "write_json", interrupt_commit):
                with self.assertRaisesRegex(RuntimeError, "before method commit"):
                    ExperimentRunner(
                        config,
                        project_root=project_root,
                        options=RunOptions(run_id="crash-finalize", no_api=True),
                    ).run()
            run_root = ExperimentRunner(
                config,
                project_root=project_root,
                options=RunOptions(run_id="crash-finalize", resume=True, no_api=True),
            ).run()
            manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
            method_commit = run_root / manifest["records"][0]["artifacts"]["method_manifest"]
            self.assertTrue(method_commit.is_file())

    def test_resume_reaudits_task_state_and_rejects_tampered_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project_root = Path(temporary)
            full_config = smoke_config(project_root, "python")
            config = full_config.model_copy(update={"methods": (full_config.methods[0],)})
            runner = ExperimentRunner(
                config,
                project_root=project_root,
                options=RunOptions(run_id="tamper-resume", no_api=True),
            )
            original_append = runner._append_state

            def append_then_interrupt(path: Path, value: dict[str, object]) -> None:
                original_append(path, value)
                raise RuntimeError("simulated interruption after task state")

            runner._append_state = append_then_interrupt  # type: ignore[method-assign]
            with self.assertRaisesRegex(RuntimeError, "after task state"):
                runner.run()

            run_root = next((project_root / "runs").glob("*-tamper-resume"))
            state_path = next(run_root.rglob("task_records.jsonl"))
            state = json.loads(state_path.read_text(encoding="utf-8"))
            loaded_task = create_task_from_config(project_root, config)
            state["prompt"] = loaded_task.cursor_prefix + loaded_task.task_id
            state_path.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(LeakageDetected, "forbidden evaluator data"):
                ExperimentRunner(
                    config,
                    project_root=project_root,
                    options=RunOptions(run_id="tamper-resume", resume=True, no_api=True),
                ).run()


def create_task_from_config(project_root: Path, config: ExperimentConfig):
    """Read the safe task object exactly as the runner does."""

    from archgen.datasets import load_crosscodeeval

    return load_crosscodeeval(
        project_root / config.dataset.task_file,
        language=config.dataset.language,
    )[0].task


if __name__ == "__main__":
    unittest.main()
