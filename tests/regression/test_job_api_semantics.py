"""Regression tests for job query envelopes and parameter validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jobs.manager import JobManager


def make_manager(tmp_path: Path) -> JobManager:
    manager = JobManager(tmp_path / "jobs")
    manager._save_metadata(
        "abcdef12",
        {
            "job_id": "abcdef12",
            "job_name": "semantics",
            "script": "helper.py",
            "args": {},
            "status": "completed",
            "submitted_at": "submitted",
            "started_at": "started",
            "completed_at": "completed",
            "error": None,
        },
    )
    log_file = manager.jobs_dir / "abcdef12" / "job.log"
    log_file.write_text("line1\nline2\nline3\n")
    return manager


@pytest.mark.parametrize("tail", [-1, -100, 1.5, True])
def test_get_job_log_rejects_invalid_tail(tmp_path: Path, tail) -> None:
    manager = make_manager(tmp_path)

    response = manager.get_job_log("abcdef12", tail=tail)

    assert response["status"] == "error"
    assert response["error"] == "tail must be a nonnegative integer"


def test_get_job_log_zero_tail_returns_all_lines(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    response = manager.get_job_log("abcdef12", tail=0)

    assert response["status"] == "success"
    assert response["log_lines"] == ["line1\n", "line2\n", "line3\n"]


def test_list_jobs_rejects_unknown_status(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    response = manager.list_jobs("bogus")

    assert response["status"] == "error"
    for valid_status in ("pending", "running", "completed", "failed", "cancelled"):
        assert valid_status in response["error"]


def test_get_job_status_uses_stable_envelope(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    response = manager.get_job_status("abcdef12")

    assert response["status"] == "success"
    assert response["job_status"] == "completed"
    assert response["job_id"] == "abcdef12"


@pytest.mark.parametrize("job_status", ["pending", "running", "cancelled"])
def test_get_job_status_all_states_use_success_envelope(
    tmp_path: Path,
    job_status: str,
) -> None:
    manager = make_manager(tmp_path)
    metadata = manager._load_metadata("abcdef12")
    metadata["status"] = job_status
    manager._save_metadata("abcdef12", metadata)

    response = manager.get_job_status("abcdef12")

    assert response["status"] == "success"
    assert response["job_status"] == job_status


def test_get_job_status_failed_job_keeps_error_in_success_envelope(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path)
    metadata = manager._load_metadata("abcdef12")
    metadata["status"] = "failed"
    metadata["error"] = "prediction failed"
    manager._save_metadata("abcdef12", metadata)

    response = manager.get_job_status("abcdef12")

    assert response["status"] == "success"
    assert response["job_status"] == "failed"
    assert response["error"] == "prediction failed"


def test_get_job_status_missing_job_returns_error_envelope(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path)

    response = manager.get_job_status("deadbeef")

    assert response["status"] == "error"
    assert "job_status" not in response
