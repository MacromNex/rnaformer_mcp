"""Regression tests for output and job path confinement."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
EXAMPLES = ROOT / "examples"

for path in (SRC, SCRIPTS, EXAMPLES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def script_module(name: str):
    return importlib.import_module(name)


def server_module():
    return importlib.import_module("server")


def manager_config(tmp_path: Path) -> dict[str, str]:
    return {
        "base_dir": str(tmp_path / "artifacts"),
        "models_dir": str(tmp_path / "artifacts" / "models"),
        "data_dir": str(tmp_path / "artifacts" / "data"),
    }


def test_output_root_override_and_nested_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output-root"
    working_dir = tmp_path / "cwd"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(output_root))

    manager = script_module("rna_model_manager")
    result = manager.run_rna_model_manager(
        "list_models",
        output_file="reports/nested/models.json",
        config=manager_config(tmp_path),
    )

    expected = output_root / "reports" / "nested" / "models.json"
    assert result["output_file"] == str(expected)
    assert expected.is_file()
    assert not (working_dir / "reports").exists()


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "../escaped.json",
        "reports/../../escaped.json",
        "reports/..",
    ],
)
def test_manager_rejects_traversal_output_paths(
    unsafe_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    manager = script_module("rna_model_manager")

    with pytest.raises(ValueError, match="(?i)output"):
        manager.run_rna_model_manager(
            "list_models",
            output_file=unsafe_path,
            config=manager_config(tmp_path),
        )

    assert not (tmp_path / "escaped.json").exists()


def test_manager_rejects_absolute_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    manager = script_module("rna_model_manager")
    outside = tmp_path / "outside" / "models.json"

    with pytest.raises(ValueError, match="(?i)output"):
        manager.run_rna_model_manager(
            "list_models",
            output_file=str(outside),
            config=manager_config(tmp_path),
        )

    assert not outside.exists()


def test_manager_rejects_symlink_escape_with_containment_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "outputs"
    sibling_root = tmp_path / "outputs-evil"
    working_dir = tmp_path / "cwd"
    output_root.mkdir()
    sibling_root.mkdir()
    working_dir.mkdir()
    (output_root / "escape").symlink_to(sibling_root, target_is_directory=True)
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(output_root))
    manager = script_module("rna_model_manager")

    with pytest.raises(ValueError, match="(?i)output"):
        manager.run_rna_model_manager(
            "list_models",
            output_file="escape/owned.json",
            config=manager_config(tmp_path),
        )

    assert not (sibling_root / "owned.json").exists()


@pytest.mark.parametrize("output_file", ["/tmp/outside.json", "C:\\outside.json"])
def test_prediction_rejects_absolute_output_before_runtime(
    output_file: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    predict = script_module("rna_structure_predict")
    config = {
        "model_path": str(tmp_path / "missing.pth"),
        "config_path": str(tmp_path / "missing.yml"),
    }

    with pytest.raises(ValueError, match="(?i)output"):
        predict.run_rna_structure_predict(
            "ACGU",
            output_file=output_file,
            config=config,
        )


def test_evaluation_rejects_absolute_output_before_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    evaluate = script_module("rna_model_evaluate")
    config = {
        "model_path": str(tmp_path / "missing.pth"),
        "config_path": str(tmp_path / "missing.yml"),
    }

    with pytest.raises(ValueError, match="(?i)output"):
        evaluate.run_rna_model_evaluate(
            "synthetic",
            output_file=str(tmp_path / "outside.json"),
            config=config,
        )


@pytest.mark.parametrize(
    "tool_name",
    ["submit_model_evaluation", "submit_batch_rna_prediction"],
)
def test_async_submit_tools_reject_unsafe_output_dir_before_submission(
    tool_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))
    server = server_module()
    submissions: list[dict] = []

    def fake_submit_job(**kwargs):
        submissions.append(kwargs)
        return {"status": "submitted", "job_id": "deadbeef"}

    monkeypatch.setattr(server.job_manager, "submit_job", fake_submit_job)
    tool = getattr(server, tool_name).fn
    kwargs = {"output_dir": "../escape"}
    if tool_name == "submit_batch_rna_prediction":
        kwargs["sequences"] = ["ACGU"]

    response = tool(**kwargs)

    assert response["status"] == "error"
    assert "output" in response["error"].lower()
    assert submissions == []


@pytest.mark.parametrize(
    "method_name",
    ["get_job_status", "get_job_result", "get_job_log", "cancel_job"],
)
@pytest.mark.parametrize(
    "job_id",
    [
        "",
        "ABCDEF12",
        "abcdef1",
        "abcdef123",
        "abcdefgg",
        "../abcdef12",
    ],
)
def test_job_operations_reject_noncanonical_job_ids(
    method_name: str,
    job_id: str,
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(tmp_path / "jobs")
    response = getattr(manager, method_name)(job_id)

    assert response["status"] == "error"
    assert "invalid job_id" in response["error"].lower()


@pytest.mark.parametrize(
    "method_name",
    ["get_job_status", "get_job_result", "get_job_log"],
)
def test_job_operations_reject_symlinked_job_directory_escape(
    method_name: str,
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    outside = tmp_path / "outside"
    jobs_dir.mkdir()
    outside.mkdir()
    (outside / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "abcdef12",
                "job_name": "secret",
                "status": "completed",
            }
        )
    )
    (outside / "output.json").write_text('{"secret": "do-not-read"}')
    (outside / "job.log").write_text("do-not-read\n")
    (jobs_dir / "abcdef12").symlink_to(outside, target_is_directory=True)
    manager = JobManager(jobs_dir)

    response = getattr(manager, method_name)("abcdef12")

    assert response["status"] == "error"
    assert "invalid job_id" in response["error"].lower()
    assert "do-not-read" not in json.dumps(response)


def test_valid_job_id_rejects_negative_log_tail(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "0123abcd"
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "0123abcd",
                "job_name": "valid",
                "status": "completed",
            }
        )
    )
    (job_dir / "output.json").write_text('{"value": 42}')
    (job_dir / "job.log").write_text("one\ntwo\nthree\n")
    manager = JobManager(jobs_dir)

    status = manager.get_job_status("0123abcd")
    result = manager.get_job_result("0123abcd")
    log = manager.get_job_log("0123abcd", tail=-1)

    assert status["status"] == "success"
    assert status["job_status"] == "completed"
    assert result == {"status": "success", "result": {"value": 42}}
    assert log["status"] == "error"
    assert log["error"] == "tail must be a nonnegative integer"


def test_status_rejects_symlinked_metadata_file(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    outside_metadata = tmp_path / "outside-metadata.json"
    outside_metadata.write_text(
        json.dumps(
            {
                "job_id": "abcdef12",
                "job_name": "secret-job",
                "status": "completed",
            }
        )
    )
    (job_dir / "metadata.json").symlink_to(outside_metadata)
    manager = JobManager(jobs_dir)

    response = manager.get_job_status("abcdef12")

    assert response["status"] == "error"
    assert "secret-job" not in json.dumps(response)


def test_result_rejects_symlinked_output_file(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "abcdef12",
                "job_name": "valid",
                "status": "completed",
            }
        )
    )
    outside_output = tmp_path / "outside-output.json"
    outside_output.write_text('{"secret": "do-not-read"}')
    (job_dir / "output.json").symlink_to(outside_output)
    manager = JobManager(jobs_dir)

    response = manager.get_job_result("abcdef12")

    assert response["status"] == "error"
    assert "do-not-read" not in json.dumps(response)


def test_log_rejects_symlinked_log_file(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    outside_log = tmp_path / "outside.log"
    outside_log.write_text("do-not-read\n")
    (job_dir / "job.log").symlink_to(outside_log)
    manager = JobManager(jobs_dir)

    response = manager.get_job_log("abcdef12")

    assert response["status"] == "error"
    assert "do-not-read" not in json.dumps(response)


def test_cancel_rejects_symlinked_metadata_before_terminate_or_rewrite(
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    class FakeProcess:
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    outside_metadata = tmp_path / "outside-metadata.json"
    original_metadata = {
        "job_id": "abcdef12",
        "job_name": "secret-job",
        "status": "running",
        "completed_at": None,
    }
    outside_metadata.write_text(json.dumps(original_metadata))
    (job_dir / "metadata.json").symlink_to(outside_metadata)
    manager = JobManager(jobs_dir)
    process = FakeProcess()
    manager._running_jobs["abcdef12"] = process

    response = manager.cancel_job("abcdef12")

    assert response["status"] == "error"
    assert process.terminated is False
    assert json.loads(outside_metadata.read_text()) == original_metadata


def test_cancel_terminates_with_malformed_metadata_without_rewriting(
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    class FakeProcess:
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    metadata_file = job_dir / "metadata.json"
    metadata_file.write_text('{"status": ')
    manager = JobManager(jobs_dir)
    process = FakeProcess()
    manager._running_jobs["abcdef12"] = process

    response = manager.cancel_job("abcdef12")

    assert response["status"] == "success"
    assert process.terminated is True
    assert metadata_file.read_text() == '{"status": '


def test_cancel_terminates_with_recursive_metadata_without_rewriting(
    tmp_path: Path,
) -> None:
    from jobs.manager import JobManager

    class FakeProcess:
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "abcdef12"
    job_dir.mkdir(parents=True)
    metadata_file = job_dir / "metadata.json"
    recursive_json = "[" * 2000 + "0" + "]" * 2000
    metadata_file.write_text(recursive_json)
    manager = JobManager(jobs_dir)
    process = FakeProcess()
    manager._running_jobs["abcdef12"] = process

    response = manager.cancel_job("abcdef12")

    assert response["status"] == "success"
    assert process.terminated is True
    assert metadata_file.read_text() == recursive_json


def test_internal_job_output_path_is_trusted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager

    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
        ),
    )
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    writer = scripts_dir / "writer.py"
    writer.write_text(
        "\n".join(
            [
                "import argparse",
                "import sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(SRC)!r})",
                "from path_policy import resolve_output_path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--output', required=True)",
                "args = parser.parse_args()",
                "output = resolve_output_path(args.output)",
                "Path(output).write_text('trusted')",
            ]
        )
    )
    manager = JobManager(tmp_path / "jobs")

    submitted = manager.submit_job(str(writer), {}, job_name="trusted-output")
    job_id = submitted["job_id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = manager.get_job_status(job_id)
        if status["job_status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.02)

    assert status["status"] == "success", status
    assert status["job_status"] == "completed", status
    assert (tmp_path / "jobs" / job_id / "output.json").read_text() == "trusted"


def prediction_example_payload() -> dict:
    return {
        "sequence": "ACGU",
        "sequence_length": 4,
        "base_pairs": [],
        "confidence_scores": [],
        "matrix_pairs": [],
        "matrix_confidence_scores": [],
        "raw_total_pairs": 0,
        "decode_strategy": "greedy_noncrossing",
        "cycling_applied": 0,
        "cycling_steps": 0,
        "device": "cpu",
        "model_path": "model.pth",
        "config_path": "model.yml",
    }


def evaluation_example_payload() -> dict:
    return {
        "model_path": "model.pth",
        "config_path": "model.yml",
        "cycling_steps": 0,
        "cycling_applied": 0,
        "decode_strategy": "greedy_noncrossing",
        "device": "cpu",
        "evaluation_time_seconds": 0.1,
        "dataset_results": {
            "pdb_ts1": {
                "dataset_name": "pdb_ts1",
                "num_samples": 1,
                "processed_samples": 1,
                "cycling_steps": 0,
                "overall_metrics": {"f1_score": 0.0},
            }
        },
    }


@pytest.mark.parametrize(
    ("module_name", "saver_name", "payload_factory"),
    [
        (
            "use_case_1_rna_prediction",
            "save_results",
            prediction_example_payload,
        ),
        (
            "use_case_2_model_evaluation",
            "save_evaluation_results",
            evaluation_example_payload,
        ),
    ],
)
def test_example_scripts_route_outputs_through_path_policy(
    module_name: str,
    saver_name: str,
    payload_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "outputs"
    working_dir = tmp_path / "cwd"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(output_root))
    module = importlib.import_module(module_name)
    save = getattr(module, saver_name)

    save(payload_factory(), "examples/nested/result.json")

    expected = output_root / "examples" / "nested" / "result.json"
    assert json.loads(expected.read_text())["device"] == "cpu"
    assert not (working_dir / "examples").exists()

    with pytest.raises(ValueError, match="(?i)output"):
        save(payload_factory(), "../escaped.json")
    assert not (tmp_path / "escaped.json").exists()
