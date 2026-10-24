"""Regression tests for job process groups, reconciliation, and stdio EOF."""

from __future__ import annotations

import importlib
import io
import json
import os
import selectors
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


HELPER_SOURCE = """
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def parse_bool(value):
    return str(value).lower() == "true"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--pid_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--spawn_child", type=parse_bool, default=False)
    parser.add_argument("--ignore_term", type=parse_bool, default=False)
    args = parser.parse_args()

    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    pids = {"parent": os.getpid()}
    child = None
    if args.spawn_child:
        child_code = (
            "import signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(60)"
        )
        child = subprocess.Popen([sys.executable, "-c", child_code])
        pids["child"] = child.pid

    Path(args.pid_file).write_text(json.dumps(pids))
    time.sleep(args.seconds)
    Path(args.output).write_text(json.dumps({"pids": pids}))
    if child is not None:
        child.wait()


if __name__ == "__main__":
    main()
"""


@pytest.fixture(autouse=True)
def job_python_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
        ),
    )


@pytest.fixture
def helper_script(tmp_path: Path) -> Path:
    script = tmp_path / "lifecycle_helper.py"
    script.write_text(textwrap.dedent(HELPER_SOURCE))
    return script


def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition was not met before timeout")


def read_pids(pid_file: Path) -> dict[str, int]:
    wait_until(pid_file.exists)
    return json.loads(pid_file.read_text())


def pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            return stat_path.read_text().split()[2] != "Z"
        except (IndexError, OSError):
            pass
    return True


def process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def submit_helper(
    manager,
    helper_script: Path,
    tmp_path: Path,
    *,
    name: str,
    spawn_child: bool = False,
    ignore_term: bool = False,
) -> tuple[str, Path]:
    pid_file = tmp_path / f"{name}.json"
    submitted = manager.submit_job(
        str(helper_script),
        {
            "seconds": 30,
            "pid_file": str(pid_file),
            "spawn_child": spawn_child,
            "ignore_term": ignore_term,
        },
        job_name=name,
    )
    return submitted["job_id"], pid_file


def test_cancel_preserves_cancelled_status_and_kills_process_group(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.5,
        termination_kill_wait_seconds=2.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name="cancel_race",
        spawn_child=True,
    )
    pids = read_pids(pid_file)
    metadata_path = tmp_path / "jobs" / job_id / "metadata.json"
    wait_until(
        lambda: json.loads(metadata_path.read_text()).get("process_group_pid")
        == pids["parent"]
    )
    metadata = json.loads(metadata_path.read_text())

    response = manager.cancel_job(job_id)

    assert response["status"] == "success"
    assert metadata["owner_pid"] == os.getpid()
    assert metadata["owner_identity"]["pid"] == os.getpid()
    assert metadata["process_group_pid"] == pids["parent"]
    assert metadata["process_group_identity"]["pid"] == pids["parent"]
    assert process_group_exists(pids["parent"]) is False
    assert pid_exists(pids["parent"]) is False
    assert pid_exists(pids["child"]) is False

    wait_until(lambda: not manager._job_threads)
    final_metadata = json.loads(metadata_path.read_text())
    assert final_metadata["cancel_requested"] is True
    assert final_metadata["status"] == "cancelled"
    assert manager.get_job_status(job_id)["job_status"] == "cancelled"


def test_cancel_escalates_to_sigkill_after_grace_period(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.15,
        termination_kill_wait_seconds=2.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name="ignore_term",
        ignore_term=True,
    )
    pids = read_pids(pid_file)

    started = time.monotonic()
    response = manager.cancel_job(job_id)
    elapsed = time.monotonic() - started

    assert response["status"] == "success"
    assert elapsed >= 0.15
    assert elapsed < 3.0
    assert process_group_exists(pids["parent"]) is False
    assert manager.get_job_status(job_id)["job_status"] == "cancelled"


@pytest.mark.parametrize("operation", ["cancel", "shutdown"])
def test_cancel_and_shutdown_refuse_reused_process_group_identity(
    operation: str,
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=1.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name=f"identity-{operation}",
    )
    pids = read_pids(pid_file)
    metadata_path = tmp_path / "jobs" / job_id / "metadata.json"
    wait_until(
        lambda: (
            json.loads(metadata_path.read_text()).get("process_group_identity")
            is not None
        )
    )
    metadata = json.loads(metadata_path.read_text())
    metadata["process_group_identity"]["start_time_ticks"] += 1
    metadata_path.write_text(json.dumps(metadata))
    job_process = manager._running_jobs[job_id]

    try:
        if operation == "cancel":
            response = manager.cancel_job(job_id)
            assert response["status"] == "error"
            assert "identity" in response["error"].lower()
        else:
            response = manager.shutdown()
            assert response["status"] == "error"
            assert "identity" in " ".join(response["errors"].values()).lower()

        assert process_group_exists(pids["parent"]) is True
        assert job_process.poll() is None
    finally:
        try:
            os.killpg(pids["parent"], signal.SIGKILL)
        except ProcessLookupError:
            pass
        job_process.wait(timeout=5)
        wait_until(lambda: not manager._job_threads)


def test_sigkill_rechecks_process_group_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager
    import jobs.manager as manager_module

    manager = JobManager(tmp_path / "jobs")
    identity = {
        "boot_id": "test-boot",
        "pid": 424242,
        "start_time_ticks": 10,
    }
    statuses = iter(["matched", "mismatched"])
    signals = []
    process = SimpleNamespace(pid=424242, poll=lambda: None)
    monkeypatch.setattr(
        manager,
        "_identity_status",
        lambda *args, **kwargs: next(statuses),
    )
    monkeypatch.setattr(
        manager,
        "_wait_for_group_exit",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        manager,
        "_process_group_exists",
        lambda pid: True,
    )
    monkeypatch.setattr(
        manager_module.os,
        "killpg",
        lambda pid, sent_signal: signals.append((pid, sent_signal)),
    )

    terminated, error = manager._terminate_posix_group(
        424242,
        process,
        expected_identity=identity,
    )

    assert terminated is False
    assert "identity" in error.lower()
    assert signals == [(424242, signal.SIGTERM)]


def write_running_metadata(
    jobs_dir: Path,
    *,
    job_id: str,
    owner_pid: int,
    owner_identity: dict | None,
    process_group_pid: int,
    process_group_identity: dict | None,
) -> Path:
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    metadata_path = job_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job_name": "stale-running",
                "status": "running",
                "submitted_at": "2026-10-24T00:00:00",
                "started_at": "2026-10-24T00:00:01",
                "completed_at": None,
                "error": None,
                "owner_pid": owner_pid,
                "owner_identity": owner_identity,
                "process_group_pid": process_group_pid,
                "process_group_identity": process_group_identity,
                "cancel_requested": False,
            }
        )
    )
    return metadata_path


def start_detached_helper(helper_script: Path, tmp_path: Path, name: str):
    pid_file = tmp_path / f"{name}.json"
    process = subprocess.Popen(
        [
            sys.executable,
            str(helper_script),
            "--seconds",
            "30",
            "--pid_file",
            str(pid_file),
            "--output",
            str(tmp_path / f"{name}-output.json"),
        ],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    read_pids(pid_file)
    return process


def dead_owner_identity() -> tuple[int, dict]:
    from jobs.manager import JobManager

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    identity = JobManager._process_identity(process.pid)
    assert identity is not None
    process.kill()
    process.wait(timeout=5)
    return process.pid, identity


def terminate_detached(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def test_restart_reconciles_dead_owner_and_terminates_surviving_group(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    detached = start_detached_helper(helper_script, tmp_path, "stale")
    dead_owner = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    dead_owner_identity = JobManager._process_identity(dead_owner.pid)
    assert dead_owner_identity is not None
    dead_owner.kill()
    dead_owner.wait(timeout=5)
    jobs_dir = tmp_path / "jobs"
    metadata_path = write_running_metadata(
        jobs_dir,
        job_id="abcdef12",
        owner_pid=dead_owner.pid,
        owner_identity=dead_owner_identity,
        process_group_pid=detached.pid,
        process_group_identity=JobManager._process_identity(detached.pid),
    )

    JobManager(
        jobs_dir,
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=2.0,
    )

    detached.wait(timeout=5)
    assert process_group_exists(detached.pid) is False
    metadata = json.loads(metadata_path.read_text())
    assert metadata["status"] == "failed"
    assert "interrupt" in metadata["error"].lower()
    assert str(dead_owner.pid) in metadata["error"]


def test_restart_leaves_job_owned_by_live_process_untouched(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    detached = start_detached_helper(helper_script, tmp_path, "live-owner")
    jobs_dir = tmp_path / "jobs"
    metadata_path = write_running_metadata(
        jobs_dir,
        job_id="abcdef13",
        owner_pid=os.getpid(),
        owner_identity=JobManager._process_identity(os.getpid()),
        process_group_pid=detached.pid,
        process_group_identity=JobManager._process_identity(detached.pid),
    )

    try:
        JobManager(
            jobs_dir,
            termination_grace_seconds=0.2,
            termination_kill_wait_seconds=2.0,
        )

        assert process_group_exists(detached.pid) is True
        metadata = json.loads(metadata_path.read_text())
        assert metadata["status"] == "running"
    finally:
        terminate_detached(detached)


def test_reconciliation_does_not_trust_reused_owner_pid(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    detached = start_detached_helper(helper_script, tmp_path, "reused-owner")
    live_owner_identity = JobManager._process_identity(os.getpid())
    assert live_owner_identity is not None
    reused_owner_identity = dict(live_owner_identity)
    reused_owner_identity["start_time_ticks"] += 1
    jobs_dir = tmp_path / "jobs"
    write_running_metadata(
        jobs_dir,
        job_id="abcdef14",
        owner_pid=os.getpid(),
        owner_identity=reused_owner_identity,
        process_group_pid=detached.pid,
        process_group_identity=JobManager._process_identity(detached.pid),
    )

    try:
        JobManager(
            jobs_dir,
            termination_grace_seconds=0.2,
            termination_kill_wait_seconds=2.0,
        )

        detached.wait(timeout=5)
        assert process_group_exists(detached.pid) is False
        metadata = json.loads(
            (jobs_dir / "abcdef14" / "metadata.json").read_text()
        )
        assert metadata["status"] == "failed"
        assert "interrupt" in metadata["error"].lower()
    finally:
        terminate_detached(detached)


def test_reconciliation_never_signals_unverified_process_group(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    detached = start_detached_helper(helper_script, tmp_path, "pgid-reuse")
    owner_pid, owner_identity = dead_owner_identity()
    process_group_identity = JobManager._process_identity(detached.pid)
    assert process_group_identity is not None
    mismatched_identity = dict(process_group_identity)
    mismatched_identity["start_time_ticks"] += 1
    jobs_dir = tmp_path / "jobs"
    metadata_path = write_running_metadata(
        jobs_dir,
        job_id="abcdef15",
        owner_pid=owner_pid,
        owner_identity=owner_identity,
        process_group_pid=detached.pid,
        process_group_identity=mismatched_identity,
    )

    try:
        JobManager(
            jobs_dir,
            termination_grace_seconds=0.2,
            termination_kill_wait_seconds=2.0,
        )

        assert process_group_exists(detached.pid) is True
        assert detached.poll() is None
        metadata = json.loads(metadata_path.read_text())
        assert metadata["status"] == "failed"
        assert "identity" in metadata["error"].lower()
        assert "not signaled" in metadata["error"].lower()
    finally:
        terminate_detached(detached)


def test_cancel_before_worker_spawn_finishes_cancelled(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    class GatedJobManager(JobManager):
        def __init__(self, *args, **kwargs):
            self.begin_entered = threading.Event()
            self.allow_begin = threading.Event()
            super().__init__(*args, **kwargs)

        def _begin_job(self, job_id: str) -> bool:
            self.begin_entered.set()
            if not self.allow_begin.wait(timeout=5):
                raise TimeoutError("test did not release job startup")
            return super()._begin_job(job_id)

    manager = GatedJobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=2.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name="pre-spawn-cancel",
    )
    assert manager.begin_entered.wait(timeout=5)
    cancel_result = {}

    cancel_thread = threading.Thread(
        target=lambda: cancel_result.update(manager.cancel_job(job_id))
    )
    cancel_thread.start()
    try:
        wait_until(lambda: job_id in manager._cancel_requested)
    finally:
        manager.allow_begin.set()
        cancel_thread.join(timeout=5)

    assert not cancel_thread.is_alive()
    assert cancel_result["status"] == "success"
    assert pid_file.exists() is False
    metadata = json.loads(
        (tmp_path / "jobs" / job_id / "metadata.json").read_text()
    )
    assert metadata["process_group_pid"] is None
    assert metadata["cancel_requested"] is True
    assert metadata["status"] == "cancelled"
    assert not manager._job_threads
    assert not manager._running_jobs


def test_post_spawn_metadata_failure_terminates_entire_process_group(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    class FailingSpawnMetadataManager(JobManager):
        def __init__(self, *args, **kwargs):
            self.failure_injected = False
            super().__init__(*args, **kwargs)

        def _save_metadata(self, job_id: str, metadata: dict) -> None:
            if (
                metadata.get("process_group_pid") is not None
                and not self.failure_injected
            ):
                pid_file = Path(metadata["args"]["pid_file"])
                wait_until(pid_file.exists)
                self.failure_injected = True
                raise OSError("forced post-spawn metadata save failure")
            super()._save_metadata(job_id, metadata)

    manager = FailingSpawnMetadataManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=2.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name="post-spawn-save-failure",
        spawn_child=True,
    )
    pids = read_pids(pid_file)

    try:
        wait_until(lambda: job_id not in manager._job_threads)
        metadata = json.loads(
            (tmp_path / "jobs" / job_id / "metadata.json").read_text()
        )
        assert metadata["status"] == "failed"
        assert "forced post-spawn metadata save failure" in metadata["error"]
        assert process_group_exists(pids["parent"]) is False
        assert pid_exists(pids["parent"]) is False
        assert pid_exists(pids["child"]) is False
    finally:
        if process_group_exists(pids["parent"]):
            try:
                os.killpg(pids["parent"], signal.SIGKILL)
            except ProcessLookupError:
                pass
        wait_until(lambda: not manager._job_threads)


def test_reaped_process_is_unregistered_before_output_publication(
    tmp_path: Path,
    helper_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(tmp_path / "jobs")
    publication_started = threading.Event()
    allow_publication = threading.Event()

    def block_publication(job_id: str, returncode: int | None) -> None:
        publication_started.set()
        if not allow_publication.wait(timeout=5):
            raise TimeoutError("test did not release output publication")

    monkeypatch.setattr(manager, "_publish_job_output", block_publication)
    submitted = manager.submit_job(
        str(helper_script),
        {
            "seconds": 0,
            "pid_file": str(tmp_path / "reaped.json"),
            "spawn_child": False,
            "ignore_term": False,
        },
        job_name="reaped-before-publication",
    )
    job_id = submitted["job_id"]

    try:
        assert publication_started.wait(timeout=5)
        assert job_id not in manager._running_jobs
    finally:
        allow_publication.set()
        wait_until(lambda: not manager._job_threads)


def test_metadata_writes_never_expose_partial_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager
    import jobs.manager as manager_module

    manager = JobManager(tmp_path / "jobs")
    job_dir = manager.jobs_dir / "abcdef12"
    job_dir.mkdir()
    metadata_path = job_dir / "metadata.json"
    manager._write_metadata_file(metadata_path, {"status": "old"})
    original_dump = manager_module.json.dump
    write_started = threading.Event()
    allow_write = threading.Event()
    fsync_calls = []

    def slow_dump(data, stream, **kwargs) -> None:
        stream.write('{"status":')
        stream.flush()
        write_started.set()
        if not allow_write.wait(timeout=5):
            raise TimeoutError("test did not release metadata write")
        stream.seek(0)
        stream.truncate()
        original_dump(data, stream, **kwargs)

    monkeypatch.setattr(manager_module.json, "dump", slow_dump)
    real_fsync = manager_module.os.fsync
    monkeypatch.setattr(
        manager_module.os,
        "fsync",
        lambda descriptor: (
            fsync_calls.append(descriptor),
            real_fsync(descriptor),
        )[1],
    )
    writer = threading.Thread(
        target=manager._save_metadata,
        args=("abcdef12", {"status": "new"}),
    )
    writer.start()

    try:
        assert write_started.wait(timeout=5)
        metadata = manager._read_metadata_file(metadata_path)
        assert metadata == {"status": "old"}
    finally:
        allow_write.set()
        writer.join(timeout=5)

    assert not writer.is_alive()
    assert manager._read_metadata_file(metadata_path) == {"status": "new"}
    assert fsync_calls
    assert list(job_dir.glob(".metadata.json.*.tmp")) == []


def test_metadata_reader_tolerates_partial_json(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    manager = JobManager(tmp_path / "jobs")
    job_dir = manager.jobs_dir / "abcdef12"
    job_dir.mkdir()
    (job_dir / "metadata.json").write_text('{"status":')

    response = manager.get_job_status("abcdef12")

    assert response["status"] == "error"
    assert "not found" in response["error"].lower()


def test_shutdown_waits_for_inflight_submission_and_started_worker(
    tmp_path: Path,
    helper_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=2.0,
    )
    start_entered = threading.Event()
    allow_start = threading.Event()
    real_start = threading.Thread.start

    def blocking_start(thread: threading.Thread) -> None:
        target = getattr(thread, "_target", None)
        if target is not None and getattr(target, "__name__", "") == "run_job":
            start_entered.set()
            if not allow_start.wait(timeout=5):
                raise TimeoutError("test did not allow worker start")
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", blocking_start)
    submit_result = {}
    submit_errors = []
    shutdown_result = {}
    shutdown_errors = []
    shutdown_started = threading.Event()

    def submit() -> None:
        try:
            submit_result.update(
                manager.submit_job(
                    str(helper_script),
                    {
                        "seconds": 30,
                        "pid_file": str(tmp_path / "race.json"),
                        "spawn_child": False,
                        "ignore_term": False,
                    },
                    job_name="start-race",
                )
            )
        except BaseException as exc:
            submit_errors.append(exc)

    def shutdown() -> None:
        shutdown_started.set()
        try:
            shutdown_result.update(manager.shutdown())
        except BaseException as exc:
            shutdown_errors.append(exc)

    submit_thread = threading.Thread(target=submit)
    shutdown_thread = threading.Thread(target=shutdown)
    submit_thread.start()
    try:
        assert start_entered.wait(timeout=5)
        shutdown_thread.start()
        assert shutdown_started.wait(timeout=5)
        time.sleep(0.1)
        assert shutdown_thread.is_alive()
    finally:
        allow_start.set()
        submit_thread.join(timeout=5)
        shutdown_thread.join(timeout=5)

    assert not submit_thread.is_alive()
    assert not shutdown_thread.is_alive()
    assert submit_errors == []
    assert shutdown_errors == []
    assert submit_result["status"] == "submitted"
    assert shutdown_result["status"] == "success"
    job_id = submit_result["job_id"]
    metadata = json.loads(
        (tmp_path / "jobs" / job_id / "metadata.json").read_text()
    )
    assert metadata["status"] == "failed"
    assert "shutdown" in metadata["error"].lower()
    assert not manager._job_threads
    assert not manager._running_jobs


def test_submission_rejected_after_shutdown(tmp_path: Path) -> None:
    from jobs.manager import JobManager

    manager = JobManager(tmp_path / "jobs")
    manager.shutdown()

    response = manager.submit_job(str(tmp_path / "unused.py"), {})

    assert response["status"] == "error"
    assert "shutting down" in response["error"].lower()


def test_shutdown_terminates_groups_and_finalizes_running_jobs(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    manager = JobManager(
        tmp_path / "jobs",
        termination_grace_seconds=0.2,
        termination_kill_wait_seconds=2.0,
    )
    job_id, pid_file = submit_helper(
        manager,
        helper_script,
        tmp_path,
        name="shutdown",
        spawn_child=True,
        ignore_term=True,
    )
    pids = read_pids(pid_file)

    response = manager.shutdown()

    assert response["status"] == "success"
    assert job_id in response["terminated_job_ids"]
    assert process_group_exists(pids["parent"]) is False
    assert pid_exists(pids["child"]) is False
    assert not manager._job_threads
    metadata = json.loads(
        (tmp_path / "jobs" / job_id / "metadata.json").read_text()
    )
    assert metadata["status"] == "failed"
    assert "shutdown" in metadata["error"].lower()
    assert manager.shutdown()["status"] == "success"


def test_stdio_wrapper_closes_write_stream_after_server_returns() -> None:
    transport = importlib.import_module("stdio_transport")
    events: list[str] = []
    stdout = io.StringIO()

    class FakeServer:
        def run(self, *, transport: str) -> None:
            events.append(f"run:{transport}")

    def shutdown() -> None:
        events.append("shutdown")

    transport.run_stdio(FakeServer(), shutdown=shutdown, stdout=stdout)

    assert events == ["run:stdio", "shutdown"]
    assert stdout.closed is True


def test_real_mcp_stdio_exits_cleanly_after_tool_call_on_eof() -> None:
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "lifecycle-regression", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "list_jobs", "arguments": {}},
        },
    ]
    payload = "".join(
        json.dumps(message, separators=(",", ":")) + "\n"
        for message in messages
    )
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "server.py")],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    responses = []
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        process.stdin.write(payload)
        process.stdin.flush()
        deadline = time.monotonic() + 10
        while {response.get("id") for response in responses} != {1, 2}:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("MCP responses were not received")
            line = process.stdout.readline()
            if not line:
                raise TimeoutError("MCP server closed stdout before responding")
            responses.append(json.loads(line))

        process.stdin.close()
        process.wait(timeout=10)
        stdout_tail = process.stdout.read()
        stderr = process.stderr.read()
    except (TimeoutError, subprocess.TimeoutExpired):
        process.kill()
        process.communicate()
        pytest.fail("MCP server did not exit after stdin EOF")
    finally:
        selector.close()

    assert process.returncode == 0, stderr[-4000:]
    assert [response["id"] for response in responses] == [1, 2]
    assert stdout_tail == ""
