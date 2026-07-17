from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from archgen.reporting import (
    ManifestValidationError,
    ReportRecord,
    ablation_rows,
    collect_report_records,
    generate_reports,
    load_run_manifest,
)
from archgen.timing import (
    FINE_RETRIEVAL,
    TOTAL_ONLINE,
    SpanRecorder,
    summarize_samples,
)


class _Clock:
    def __init__(self, *values: int) -> None:
        self._values = iter(values)

    def __call__(self) -> int:
        return next(self._values)


def _wall_clock() -> datetime:
    return datetime(2026, 1, 2, tzinfo=UTC)


class TimingTests(unittest.TestCase):
    def test_nested_spans_keep_actual_durations_and_start_order(self) -> None:
        recorder = SpanRecorder(
            clock_ns=_Clock(0, 1_000_000_000, 3_000_000_000, 5_000_000_000),
            wall_clock=_wall_clock,
            strict_names=True,
        )
        with recorder.span(TOTAL_ONLINE, network=True) as total:
            total.annotate(task_id="task-1")
            with recorder.span(FINE_RETRIEVAL, cache_hit=True, retry_count=2):
                pass

        outer, inner = recorder.events
        self.assertEqual((outer.sequence, inner.sequence), (1, 2))
        self.assertEqual(outer.duration_seconds, 5.0)
        self.assertEqual(inner.duration_seconds, 2.0)
        self.assertEqual(inner.parent_id, outer.span_id)
        self.assertEqual(inner.depth, 1)
        self.assertTrue(inner.cache_hit)
        self.assertEqual(inner.retry_count, 2)
        self.assertEqual(outer.metadata["task_id"], "task-1")
        recorder.validate_measured_totals()

    def test_total_online_must_be_independently_measured(self) -> None:
        recorder = SpanRecorder(clock_ns=_Clock(0, 1), wall_clock=_wall_clock)
        with recorder.span(FINE_RETRIEVAL):
            pass
        with self.assertRaisesRegex(ValueError, TOTAL_ONLINE):
            recorder.validate_measured_totals()

    def test_failed_span_is_recorded_and_exception_propagates(self) -> None:
        recorder = SpanRecorder(clock_ns=_Clock(0, 100), wall_clock=_wall_clock)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with recorder.span("custom"):
                raise RuntimeError("boom")
        event = recorder.events[0]
        self.assertTrue(event.failed)
        self.assertEqual(event.metadata["error_type"], "RuntimeError")

    def test_summary_statistics_use_sample_std_and_linear_iqr(self) -> None:
        summary = summarize_samples(
            [
                {
                    "name": "x",
                    "duration_seconds": 1.0,
                    "cache_hit": True,
                    "warmup": True,
                    "network": False,
                    "retry_count": 0,
                    "failed": False,
                },
                {
                    "name": "x",
                    "duration_seconds": 3.0,
                    "cache_hit": False,
                    "warmup": False,
                    "network": True,
                    "retry_count": 2,
                    "failed": True,
                },
            ]
        )["x"]
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["total_observations"], 2)
        self.assertEqual(summary["mean"], 3.0)
        self.assertEqual(summary["sample_std"], 0.0)
        self.assertEqual(summary["median"], 3.0)
        self.assertEqual(summary["iqr"], 0.0)
        self.assertEqual(summary["cache_hits"], 0)
        self.assertEqual(summary["warmups"], 1)
        self.assertEqual(summary["network_calls"], 1)
        self.assertEqual(summary["retries"], 2)
        self.assertEqual(summary["failures"], 1)

    def test_secret_like_metadata_is_rejected(self) -> None:
        recorder = SpanRecorder(clock_ns=_Clock(0, 1), wall_clock=_wall_clock)
        with self.assertRaisesRegex(ValueError, "sensitive"):
            recorder.span("x", metadata={"api_" + "key": "must-not-be-recorded"})

    def test_strict_name_validation(self) -> None:
        recorder = SpanRecorder(strict_names=True)
        with self.assertRaisesRegex(ValueError, "non-canonical"):
            recorder.span("invented")


class ReportingTests(unittest.TestCase):
    def _write_manifest(self, root: Path) -> Path:
        manifest = root / "run_manifest.json"
        payload = {
            "run_id": "run-1",
            "provenance": {"run_id": "run-1", "git_commit": "abc"},
            "language": "python",
            "method": "reacc_archgen",
            "config": "lambda-0.5",
            "fidelity": "upstream",
            "parameters": {"lambda": 0.5, "K": "Auto"},
            "metrics": {"count": 1, "metrics": {"EM": 12.5, "ES": 64.0, "ID-F1": 32.0}},
            "timings": {
                "summary": {
                    "total_online": {
                        "count": 2,
                        "mean": 1.5,
                        "sample_std": 0.1,
                        "median": 1.5,
                        "iqr": 0.1,
                    }
                }
            },
        }
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        return manifest

    def test_manifest_reports_are_traceable_and_write_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runs" / "20260102-run-1"
            root.mkdir(parents=True)
            manifest = self._write_manifest(root)
            loaded = load_run_manifest(manifest)
            records = collect_report_records((loaded,))
            self.assertEqual(records[0].run_id, "run-1")
            self.assertEqual(records[0].task_count, 1)
            self.assertEqual(records[0].manifest, "runs/20260102-run-1/run_manifest.json")
            self.assertTrue(loaded.path.is_absolute())
            output = Path(temporary) / "paper_artifacts"
            with self.assertRaisesRegex(ManifestValidationError, "missing report input"):
                generate_reports((manifest,), Path(temporary) / "formal", plots=False)
            produced = generate_reports((manifest,), output, plots=False, profile="diagnostic")
            self.assertTrue(produced["metrics_csv"].is_file())
            self.assertTrue(produced["efficiency_latex"].is_file())
            self.assertNotIn("lambda_csv", produced)
            self.assertNotIn("k_csv", produced)
            self.assertFalse((output / "lambda_ablation.csv").exists())
            self.assertFalse((output / "k_ablation.csv").exists())
            self.assertTrue((output / "metrics.csv.provenance.json").is_file())
            report_manifest = json.loads(produced["report_manifest"].read_text(encoding="utf-8"))
            self.assertEqual(report_manifest["source_runs"], ["run-1"])
            self.assertEqual(
                report_manifest["source_manifests"],
                ["runs/20260102-run-1/run_manifest.json"],
            )
            metrics_rows = list(
                csv.DictReader(io.StringIO(produced["metrics_csv"].read_text(encoding="utf-8")))
            )
            self.assertEqual(
                metrics_rows[0]["source_manifest"],
                "runs/20260102-run-1/run_manifest.json",
            )
            metrics_provenance = json.loads(
                (output / "metrics.csv.provenance.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                metrics_provenance["source_manifests"],
                ["runs/20260102-run-1/run_manifest.json"],
            )
            self.assertTrue((output / "report_manifest.json.provenance.json").is_file())
            with self.assertRaises(FileExistsError):
                generate_reports((manifest,), output, plots=False, profile="diagnostic")

    def test_report_emits_only_a_parameter_that_was_actually_swept(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary) / "runs"
            first_root = runs / "20260102-run-1"
            second_root = runs / "20260102-run-2"
            first_root.mkdir(parents=True)
            second_root.mkdir(parents=True)
            first = self._write_manifest(first_root)
            second = self._write_manifest(second_root)
            payload = json.loads(second.read_text(encoding="utf-8"))
            payload["run_id"] = "run-2"
            payload["provenance"]["run_id"] = "run-2"
            payload["config"] = "lambda-0.6"
            payload["parameters"]["lambda"] = 0.6
            second.write_text(json.dumps(payload), encoding="utf-8")

            output = Path(temporary) / "paper_artifacts"
            produced = generate_reports(
                (first, second),
                output,
                plots=False,
                profile="diagnostic",
            )
            self.assertIn("lambda_csv", produced)
            self.assertNotIn("k_csv", produced)
            lambda_rows = list(
                csv.DictReader(io.StringIO(produced["lambda_csv"].read_text(encoding="utf-8")))
            )
            self.assertEqual([row["lambda"] for row in lambda_rows], ["0.5", "0.6"])

    def test_linked_artifact_checksum_and_run_id_are_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runs" / "20260102-run-1"
            root.mkdir(parents=True)
            metrics = root / "metrics.json"
            raw = json.dumps({"metrics": {"EM": 1.0}}).encode()
            metrics.write_bytes(raw)
            sidecar = metrics.with_suffix(".json.provenance.json")
            sidecar.write_text(
                json.dumps({"run_id": "run-1", "sha256": hashlib.sha256(raw).hexdigest()}),
                encoding="utf-8",
            )
            manifest = root / "run_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "run_id": "run-1",
                        "provenance": {"run_id": "run-1"},
                        "language": "python",
                        "method": "zero_shot",
                        "config": "default",
                        "artifacts": {"metrics": "metrics.json"},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(collect_report_records((load_run_manifest(manifest),))[0].metrics["EM"], 1.0)
            metrics.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ManifestValidationError, "checksum"):
                collect_report_records((load_run_manifest(manifest),))

    def test_formal_manifest_requires_its_own_valid_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runs" / "20260102-run-1"
            root.mkdir(parents=True)
            manifest = self._write_manifest(root)
            raw = manifest.read_bytes()
            manifest.with_suffix(".json.provenance.json").write_text(
                json.dumps({"run_id": "run-1", "sha256": hashlib.sha256(raw).hexdigest()}),
                encoding="utf-8",
            )
            self.assertEqual(load_run_manifest(manifest, require_sidecar=True).run_id, "run-1")
            manifest.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ManifestValidationError, "checksum"):
                load_run_manifest(manifest, require_sidecar=True)

    def test_legacy_results_tree_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            root.mkdir()
            manifest = self._write_manifest(root)
            with self.assertRaisesRegex(ManifestValidationError, "legacy results"):
                load_run_manifest(manifest)

    def test_ablation_uses_task_count_weighted_python_java_aggregate(self) -> None:
        records = tuple(
            ReportRecord(
                run_id=language,
                manifest=f"/{language}/run_manifest.json",
                language=language,
                method="HCP+ArchGen",
                config=f"lambda-{language}",
                fidelity="upstream" if language == "python" else "faithful_port",
                task_count=count,
                repository_count=1,
                parameters={"lambda": 0.5},
                metrics={"ID-F1": score},
                timings={},
            )
            for language, count, score in (("python", 2665, 10.0), ("java", 2139, 20.0))
        )
        rows = ablation_rows(records, "lambda", aggregate_languages=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["language"], "python+java-weighted")
        self.assertEqual(rows[0]["task_count"], 4804)
        self.assertAlmostEqual(rows[0]["value"], (2665 * 10.0 + 2139 * 20.0) / 4804)


if __name__ == "__main__":
    unittest.main()
