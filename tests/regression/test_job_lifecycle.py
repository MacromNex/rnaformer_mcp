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
import time
from pathlib import Path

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
    assert metadata["process_group_pid"] == pids["parent"]
    assert process_group_exists(pids["parent"]) is False
    assert pid_exists(pids["parent"]) is False
    assert pid_exists(pids["child"]) is False

    wait_until(lambda: not manager._job_threads)
    final_metadata = json.loads(metadata_path.read_text())
    assert final_metadata["cancel_requested"] is True
    assert final_metadata["status"] == "cancelled"
    assert manager.get_job_status(job_id)["status"] == "cancelled"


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
    assert manager.get_job_status(job_id)["status"] == "cancelled"


def write_running_metadata(
    jobs_dir: Path,
    *,
    job_id: str,
    owner_pid: int,
    process_group_pid: int,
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
                "process_group_pid": process_group_pid,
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


def test_restart_reconciles_dead_owner_and_terminates_surviving_group(
    tmp_path: Path,
    helper_script: Path,
) -> None:
    from jobs.manager import JobManager

    detached = start_detached_helper(helper_script, tmp_path, "stale")
    dead_owner = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_owner.wait(timeout=5)
    jobs_dir = tmp_path / "jobs"
    metadata_path = write_running_metadata(
        jobs_dir,
        job_id="abcdef12",
        owner_pid=dead_owner.pid,
        process_group_pid=detached.pid,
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
        process_group_pid=detached.pid,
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
        try:
            os.killpg(detached.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        detached.wait(timeout=5)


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
