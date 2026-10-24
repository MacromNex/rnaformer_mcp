"""Regression tests for asynchronous job and batch execution wiring."""

from __future__ import annotations

import importlib
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


HELPER_SOURCE = """
import argparse
import json
import sys
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--marker", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

Path(args.output).write_text(
    json.dumps(
        {
            "marker": args.marker,
            "executable": sys.executable,
            "script": str(Path(__file__).resolve()),
        }
    )
)
"""


def wait_for_terminal(manager, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last_status = None
    while time.monotonic() < deadline:
        last_status = manager.get_job_status(job_id)
        if last_status.get("job_status") in {
            "completed",
            "failed",
            "cancelled",
        }:
            return last_status
        time.sleep(0.02)
    raise AssertionError(f"job did not terminate; last status was {last_status!r}")


def helper_script(tmp_path: Path) -> Path:
    script = tmp_path / "async_helper.py"
    script.write_text(textwrap.dedent(HELPER_SOURCE))
    return script


def test_job_manager_uses_current_interpreter_absent_from_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager

    script = helper_script(tmp_path)
    monkeypatch.setenv("PATH", "")
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.chdir(tmp_path)

    submitted = manager.submit_job(
        script.name,
        {"marker": "empty-path"},
        job_name="empty-path",
    )
    job_id = submitted["job_id"]
    status = wait_for_terminal(manager, job_id)

    assert status["status"] == "success", status
    assert status["job_status"] == "completed", status
    result = manager.get_job_result(job_id)["result"]
    assert result["executable"] == sys.executable
    assert result["script"] == str(script.resolve())
    metadata = json.loads(
        (tmp_path / "jobs" / job_id / "metadata.json").read_text()
    )
    assert metadata["script"] == str(script.resolve())


def test_job_output_dir_is_job_scoped_published_and_staging_cleaned(
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    script = helper_script(tmp_path)
    manager = JobManager(tmp_path / "jobs")
    staging_dir = manager.create_staging_directory()
    staging_file = staging_dir / "staged-input.txt"
    staging_file.write_text("controller-owned staging")
    output_dir = tmp_path / "requested-output" / "batch"

    submitted = manager.submit_job(
        str(script),
        {"marker": "published"},
        job_name="published-output",
        output_dir=output_dir,
        output_stem="batch",
        cleanup_paths=[staging_file, staging_dir],
    )
    job_id = submitted["job_id"]
    output_file = Path(submitted["output_file"])

    assert submitted["status"] == "submitted"
    assert output_file.parent == output_dir
    assert output_file.parent.is_dir()
    assert job_id in output_file.name
    assert output_file.name.endswith(".json")

    status = wait_for_terminal(manager, job_id)
    assert status["status"] == "success", status
    assert status["job_status"] == "completed", status
    assert json.loads(output_file.read_text())["marker"] == "published"
    assert status["output_file"] == str(output_file)
    result = manager.get_job_result(job_id)
    assert result["output_file"] == str(output_file)
    assert result["result"]["marker"] == "published"
    assert staging_file.exists() is False
    assert staging_dir.exists() is False

    metadata = json.loads(
        (tmp_path / "jobs" / job_id / "metadata.json").read_text()
    )
    assert metadata["output_dir"] == str(output_dir)
    assert metadata["output_file"] == str(output_file)


def fake_batch_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    failing_sequence: str | None = None,
) -> list[str]:
    batch = importlib.import_module("batch_rna_predict")
    runtime = batch.rnaformer_runtime
    predicted_sequences: list[str] = []
    model_config = SimpleNamespace(RNAformer=SimpleNamespace(max_len=100))

    def fake_load_model_config(config_path):
        return model_config

    def fake_load_model(config_path, model_path, **kwargs):
        return object(), model_config, kwargs.get("device", "cpu")

    def fake_predict_structure(model, config, sequence, **kwargs):
        predicted_sequences.append(sequence)
        if sequence == failing_sequence:
            raise RuntimeError("synthetic prediction failure")
        return {
            "sequence": sequence,
            "sequence_length": len(sequence),
            "base_pairs": [],
            "confidence_scores": [],
            "raw_total_pairs": 0,
            "total_pairs": 0,
            "decode_strategy": "greedy_noncrossing",
            "cycling_applied": kwargs.get("cycling_steps", 0),
        }

    monkeypatch.setattr(runtime, "load_model_config", fake_load_model_config)
    monkeypatch.setattr(runtime, "load_model", fake_load_model)
    monkeypatch.setattr(runtime, "predict_structure", fake_predict_structure)
    return predicted_sequences


def batch_config_files(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "model.pth"
    config_path = tmp_path / "config.yml"
    model_path.touch()
    config_path.touch()
    return model_path, config_path


def test_batch_script_processes_two_sequences_and_writes_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = importlib.import_module("batch_rna_predict")
    predicted_sequences = fake_batch_runtime(monkeypatch)
    model_path, config_path = batch_config_files(tmp_path)
    sequences_file = tmp_path / "sequences.fasta"
    sequences_file.write_text(">first\nACGU\n>second\nUGCA\n")
    output_file = tmp_path / "results" / "batch.json"
    monkeypatch.setenv("RNAFORMER_INTERNAL_OUTPUT_ROOT", str(tmp_path))

    exit_code = batch.main(
        [
            "--sequences_file",
            str(sequences_file),
            "--output",
            str(output_file),
            "--model_path",
            str(model_path),
            "--config_path",
            str(config_path),
            "--cycling",
            "2",
            "--threshold",
            "0.5",
            "--device",
            "cpu",
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_file.read_text())
    assert payload["total_sequences"] == 2
    assert payload["successful_sequences"] == 2
    assert payload["failed_sequences"] == 0
    assert [item["sequence_id"] for item in payload["batch_results"]] == [1, 2]
    assert [item["sequence"] for item in payload["batch_results"]] == [
        "ACGU",
        "UGCA",
    ]
    assert all(item["success"] is True for item in payload["batch_results"])
    assert predicted_sequences == ["ACGU", "UGCA"]


def test_batch_script_fails_mixed_valid_and_header_only_sequence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = importlib.import_module("batch_rna_predict")
    predicted_sequences = fake_batch_runtime(monkeypatch)
    model_path, config_path = batch_config_files(tmp_path)
    sequences_file = tmp_path / "mixed.fasta"
    sequences_file.write_text(">valid\nACGUACGU\n>empty\n")
    output_file = tmp_path / "results" / "mixed.json"
    monkeypatch.setenv("RNAFORMER_INTERNAL_OUTPUT_ROOT", str(tmp_path))

    exit_code = batch.main(
        [
            "--sequences_file",
            str(sequences_file),
            "--output",
            str(output_file),
            "--model_path",
            str(model_path),
            "--config_path",
            str(config_path),
            "--cycling",
            "2",
            "--threshold",
            "0.5",
            "--device",
            "cpu",
        ]
    )

    assert exit_code != 0
    payload = json.loads(output_file.read_text())
    assert payload["total_sequences"] == 2
    assert payload["successful_sequences"] == 1
    assert payload["failed_sequences"] == 1
    assert [item["sequence_id"] for item in payload["batch_results"]] == [1, 2]
    assert payload["batch_results"][0]["success"] is True
    assert payload["batch_results"][1]["success"] is False
    assert "empty" in payload["batch_results"][1]["error"].lower()
    assert predicted_sequences == ["ACGUACGU"]


def test_batch_script_writes_partial_failure_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = importlib.import_module("batch_rna_predict")
    fake_batch_runtime(monkeypatch, failing_sequence="UGCA")
    model_path, config_path = batch_config_files(tmp_path)
    sequences_file = tmp_path / "sequences.fasta"
    sequences_file.write_text(">first\nACGU\n>second\nUGCA\n")
    output_file = tmp_path / "results" / "partial.json"
    monkeypatch.setenv("RNAFORMER_INTERNAL_OUTPUT_ROOT", str(tmp_path))

    exit_code = batch.main(
        [
            "--sequences_file",
            str(sequences_file),
            "--output",
            str(output_file),
            "--model_path",
            str(model_path),
            "--config_path",
            str(config_path),
            "--cycling",
            "2",
            "--threshold",
            "0.5",
            "--device",
            "cpu",
        ]
    )

    assert exit_code != 0
    payload = json.loads(output_file.read_text())
    assert payload["total_sequences"] == 2
    assert payload["successful_sequences"] == 1
    assert payload["failed_sequences"] == 1
    assert payload["batch_results"][0]["success"] is True
    assert payload["batch_results"][1]["success"] is False
    assert "synthetic prediction failure" in payload["batch_results"][1]["error"]


def test_batch_script_rejects_empty_input_with_nonzero_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = importlib.import_module("batch_rna_predict")
    model_path, config_path = batch_config_files(tmp_path)
    sequences_file = tmp_path / "empty.fasta"
    sequences_file.write_text("\n")
    output_file = tmp_path / "results" / "empty.json"
    monkeypatch.setenv("RNAFORMER_INTERNAL_OUTPUT_ROOT", str(tmp_path))

    exit_code = batch.main(
        [
            "--sequences_file",
            str(sequences_file),
            "--output",
            str(output_file),
            "--model_path",
            str(model_path),
            "--config_path",
            str(config_path),
            "--device",
            "cpu",
        ]
    )

    assert exit_code != 0
    payload = json.loads(output_file.read_text())
    assert payload["batch_results"] == []
    assert payload["total_sequences"] == 0
    assert "empty" in payload["error"].lower()


def test_stale_reconciliation_cleans_confined_staging_paths(
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    manager = JobManager(jobs_dir)
    staging_dir = manager.create_staging_directory(prefix="batch_")
    staged_file = staging_dir / "sequences.fasta"
    staged_file.write_text(">valid\nACGU\n")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("must survive")

    job_id = "abcdef12"
    job_dir = jobs_dir / job_id
    job_dir.mkdir()
    metadata_path = job_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job_name": "stale-batch",
                "status": "running",
                "submitted_at": "2026-10-24T00:00:00",
                "started_at": "2026-10-24T00:00:01",
                "completed_at": None,
                "error": None,
                "owner_pid": 2_147_483_647,
                "owner_identity": None,
                "process_group_pid": None,
                "process_group_identity": None,
                "cancel_requested": False,
                "staging_paths": [
                    str(staged_file),
                    str(staging_dir),
                    str(outside_file),
                ],
            }
        )
    )

    JobManager(jobs_dir, termination_grace_seconds=0.1)

    metadata = json.loads(metadata_path.read_text())
    assert metadata["status"] == "failed"
    assert staged_file.exists() is False
    assert staging_dir.exists() is False
    assert outside_file.read_text() == "must survive"


def test_evaluation_submits_supported_args_and_output_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = importlib.import_module("server")
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    submission: dict = {}

    def fake_submit_job(**kwargs):
        submission.update(kwargs)
        return {
            "status": "submitted",
            "job_id": "deadbeef",
            "output_file": str(tmp_path / "outputs" / "evaluation_deadbeef.json"),
        }

    monkeypatch.setattr(server.job_manager, "submit_job", fake_submit_job)

    response = server.submit_model_evaluation.fn(
        dataset="synthetic",
        output_dir="evaluation",
        cycling_steps=2,
        confidence_threshold=0.25,
        device="cpu",
        job_name="evaluation-wiring",
    )

    assert response["job_id"] == "deadbeef"
    assert Path(response["output_file"]).name == "evaluation_deadbeef.json"
    assert submission["script_path"] == str(
        (SCRIPTS / "rna_model_evaluate.py").resolve()
    )
    assert submission["args"] == {
        "input": "synthetic",
        "cycling": 2,
        "threshold": 0.25,
        "device": "cpu",
    }
    assert submission["output_dir"] == str(
        (tmp_path / "outputs" / "evaluation").resolve()
    )
    assert submission["output_stem"] == "evaluation"


def test_batch_submits_static_script_and_staged_sequence_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = importlib.import_module("server")
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    submission: dict = {}

    def fake_submit_job(**kwargs):
        submission.update(kwargs)
        return {
            "status": "submitted",
            "job_id": "feedface",
            "output_file": str(tmp_path / "outputs" / "batch" / "batch_feedface.json"),
        }

    monkeypatch.setattr(server.job_manager, "submit_job", fake_submit_job)

    try:
        response = server.submit_batch_rna_prediction.fn(
            sequences=["ACGU", "UGCA"],
            output_dir="batch",
            cycling_steps=2,
            confidence_threshold=0.5,
            device="cpu",
            job_name="batch-wiring",
        )

        assert response["job_id"] == "feedface"
        assert Path(response["output_file"]).name == "batch_feedface.json"
        assert submission["script_path"] == str(
            (SCRIPTS / "batch_rna_predict.py").resolve()
        )
        sequences_file = Path(submission["args"]["sequences_file"])
        assert sequences_file.is_file()
        assert sequences_file.read_text() == ">sequence_1\nACGU\n>sequence_2\nUGCA\n"
        assert set(submission["args"]) == {
            "sequences_file",
            "cycling",
            "threshold",
            "device",
        }
        assert submission["args"]["cycling"] == 2
        assert submission["args"]["threshold"] == 0.5
        assert submission["args"]["device"] == "cpu"
        assert submission["output_dir"] == str(
            (tmp_path / "outputs" / "batch").resolve()
        )
        assert submission["output_stem"] == "batch"
        assert str(sequences_file) in submission["cleanup_paths"]
        assert str(sequences_file.parent) in submission["cleanup_paths"]
        assert list(sequences_file.parent.glob("*.py")) == []
    finally:
        for cleanup_path in submission.get("cleanup_paths", []):
            path = Path(cleanup_path)
            if path.is_file() or path.is_symlink():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                try:
                    path.rmdir()
                except OSError:
                    pass


def test_batch_submission_cleans_staging_when_input_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = importlib.import_module("server")
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    monkeypatch.setattr(server.job_manager, "jobs_dir", jobs_dir)
    real_open = open

    def fail_sequences_open(file, mode="r", *args, **kwargs):
        if Path(file).name == "sequences.fasta":
            raise OSError("simulated disk full")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fail_sequences_open)

    response = server.submit_batch_rna_prediction.fn(
        sequences=["ACGU"],
        output_dir="batch",
        device="cpu",
    )

    assert response["status"] == "error"
    assert "disk full" in response["error"]
    staging_root = jobs_dir / ".staging"
    assert not staging_root.exists() or not any(staging_root.iterdir())
