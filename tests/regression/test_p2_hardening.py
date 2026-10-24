"""Regression tests for remaining P2 API and retention hardening."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def test_output_schema_helper_is_versioned() -> None:
    schema = importlib.import_module("output_schema")

    document = schema.versioned_document({"value": 1}, {"source": "test"})

    assert document["schema_version"] == schema.SCHEMA_VERSION
    assert document["result"] == {"value": 1}
    assert document["metadata"] == {"source": "test"}


def test_iupac_characters_are_explicitly_rejected() -> None:
    runtime = importlib.import_module("rnaformer_runtime")
    config = SimpleNamespace(RNAformer=SimpleNamespace(max_len=500))

    with pytest.raises(ValueError, match=r"Invalid characters.*RY"):
        runtime.validate_sequence("ACGRAY", config)


def test_create_samples_never_overwrites_existing_files(tmp_path: Path) -> None:
    manager = importlib.import_module("rna_model_manager")
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir()
    data_dir.mkdir()
    config_path = models_dir / "sample_config.yml"
    sequences_path = data_dir / "sample_sequences.txt"
    config_path.write_text("keep-config\n")
    sequences_path.write_text("keep-sequences\n")

    result = manager.create_sample_files(
        {"models_dir": str(models_dir), "data_dir": str(data_dir)}
    )

    assert config_path.read_text() == "keep-config\n"
    assert sequences_path.read_text() == "keep-sequences\n"
    assert result["created_files"] == []
    assert set(result["skipped_files"]) == {
        str(config_path),
        str(sequences_path),
    }


def test_cleanup_jobs_is_dry_run_by_default_and_preserves_active_jobs(
    tmp_path: Path,
) -> None:
    manager_module = importlib.import_module("jobs.manager")
    jobs_dir = tmp_path / "jobs"
    manager = manager_module.JobManager(jobs_dir)
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    recent = datetime.now(timezone.utc).isoformat()
    metadata = {
        "job_id": "abcdef12",
        "job_name": "old-complete",
        "status": "completed",
        "submitted_at": old,
        "started_at": old,
        "completed_at": old,
        "error": None,
    }
    manager._save_metadata("abcdef12", metadata)
    running = dict(metadata, job_id="1234abcd", job_name="running", status="running")
    manager._save_metadata("1234abcd", running)
    recent_meta = dict(metadata, job_id="fedcba98", completed_at=recent)
    manager._save_metadata("fedcba98", recent_meta)

    dry_run = manager.cleanup_jobs(max_age_days=7)

    assert dry_run["candidates"] == ["abcdef12"]
    assert (jobs_dir / "abcdef12").is_dir()
    assert (jobs_dir / "1234abcd").is_dir()
    assert (jobs_dir / "fedcba98").is_dir()

    applied = manager.cleanup_jobs(max_age_days=7, apply=True)

    assert applied["removed"] == ["abcdef12"]
    assert not (jobs_dir / "abcdef12").exists()
    assert (jobs_dir / "1234abcd").is_dir()
    assert (jobs_dir / "fedcba98").is_dir()


def test_cleanup_jobs_skips_symlink_aliases(tmp_path: Path) -> None:
    manager_module = importlib.import_module("jobs.manager")
    jobs_dir = tmp_path / "jobs"
    manager = manager_module.JobManager(jobs_dir)
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    manager._save_metadata(
        "abcdef12",
        {
            "job_id": "abcdef12",
            "status": "completed",
            "submitted_at": old,
            "completed_at": old,
        },
    )
    manager._save_metadata(
        "1234abcd",
        {
            "job_id": "1234abcd",
            "status": "running",
            "submitted_at": old,
        },
    )
    (jobs_dir / "aaaaaaaa").symlink_to(jobs_dir, target_is_directory=True)

    result = manager.cleanup_jobs(max_age_days=7, apply=True)

    assert "aaaaaaaa" not in result["removed"]
    assert jobs_dir.is_dir()
    assert (jobs_dir / "1234abcd").is_dir()


def test_cleanup_interprets_legacy_naive_timestamps_as_local_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager_module = importlib.import_module("jobs.manager")
    jobs_dir = tmp_path / "jobs"
    manager = manager_module.JobManager(jobs_dir)
    previous_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        now_local = datetime.now().replace(tzinfo=None).isoformat()
        manager._save_metadata(
            "abcdef12",
            {
                "job_id": "abcdef12",
                "status": "completed",
                "submitted_at": now_local,
                "completed_at": now_local,
            },
        )
        result = manager.cleanup_jobs(max_age_days=0.1)
    finally:
        if previous_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", previous_tz)
        time.tzset()

    assert result["candidates"] == []


def test_create_samples_does_not_follow_broken_symlink(tmp_path: Path) -> None:
    manager = importlib.import_module("rna_model_manager")
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir()
    data_dir.mkdir()
    outside = tmp_path / "outside.yml"
    (models_dir / "sample_config.yml").symlink_to(outside)

    result = manager.create_sample_files(
        {"models_dir": str(models_dir), "data_dir": str(data_dir)}
    )

    assert not outside.exists()
    assert str(models_dir / "sample_config.yml") in result["skipped_files"]


def test_batch_error_artifact_has_schema_version(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("")
    env = os.environ.copy()
    env["RNAFORMER_OUTPUT_ROOT"] = str(output_root)

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "batch_rna_predict.py"),
            "--sequences_file",
            str(empty_fasta),
            "--output",
            "error.json",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    payload = json.loads((output_root / "error.json").read_text())
    assert result.returncode == 1
    assert payload["schema_version"] == "1.0"


def test_cleanup_cli_returns_nonzero_for_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup = importlib.import_module("cleanup_jobs")
    manager_module = importlib.import_module("jobs.manager")
    monkeypatch.setattr(
        manager_module.JobManager,
        "cleanup_jobs",
        lambda self, max_age_days, apply: {
            "status": "partial",
            "errors": [{"job_id": "abcdef12", "error": "denied"}],
        },
    )

    assert cleanup.main(["--jobs-dir", str(tmp_path / "jobs"), "--apply"]) == 1
