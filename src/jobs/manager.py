"""Job management for long-running tasks."""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, Tuple
from enum import Enum
from loguru import logger
from path_policy import (
    INTERNAL_OUTPUT_ROOT_ENV,
    PathPolicyError,
    resolve_job_directory,
    resolve_job_file,
)


DEFAULT_TERMINATION_GRACE_SECONDS = 2.0
DEFAULT_TERMINATION_KILL_WAIT_SECONDS = 2.0
PROCESS_POLL_INTERVAL_SECONDS = 0.02
PROCESS_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
STAGING_DIRECTORY_NAME = ".staging"
TERMINAL_JOB_STATUSES = {
    "completed",
    "failed",
    "cancelled",
}
ACTIVE_JOB_STATUSES = {
    "pending",
    "running",
}


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync so metadata renames are durable."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


VALID_JOB_STATUSES = frozenset(status.value for status in JobStatus)


class JobManager:
    """Manages asynchronous job execution."""

    def __init__(
        self,
        jobs_dir: Path = None,
        termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
        termination_kill_wait_seconds: float = (
            DEFAULT_TERMINATION_KILL_WAIT_SECONDS
        ),
    ):
        self.jobs_dir = jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.termination_grace_seconds = max(
            0.0,
            float(termination_grace_seconds),
        )
        self.termination_kill_wait_seconds = max(
            0.0,
            float(termination_kill_wait_seconds),
        )
        self._state_lock = threading.RLock()
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._job_threads: Dict[str, threading.Thread] = {}
        self._cancel_requested: set[str] = set()
        self._cancel_failures: Dict[str, str] = {}
        self._shutdown_requested: set[str] = set()
        self._shutting_down = False
        self._reconcile_stale_jobs()

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
        *,
        output_dir: Optional[Path] = None,
        output_stem: Optional[str] = None,
        cleanup_paths: Optional[list[Path | str]] = None,
    ) -> Dict[str, Any]:
        """Submit a new job for background execution.

        Args:
            script_path: Path to the script to run
            args: Arguments to pass to the script
            job_name: Optional name for the job
            output_dir: Optional directory for the published job output
            output_stem: Optional filename prefix for the published output
            cleanup_paths: Controller-created files/directories to remove after
                the job reaches a terminal state

        Returns:
            Dict with job_id and status
        """
        absolute_script_path = str(Path(script_path).expanduser().resolve())
        staged_paths = [
            str(Path(path).expanduser().absolute()) for path in cleanup_paths or []
        ]

        with self._state_lock:
            if self._shutting_down:
                self.cleanup_staging_paths(staged_paths)
                return {
                    "status": "error",
                    "error": "Job manager is shutting down",
                }

            job_id = str(uuid.uuid4())[:8]
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            published_output_file = None
            resolved_output_dir = None
            if output_dir is not None:
                resolved_output_dir = Path(output_dir).expanduser().resolve()
                resolved_output_dir.mkdir(parents=True, exist_ok=True)
                stem = self._safe_output_stem(output_stem or job_name or "job")
                published_output_file = resolved_output_dir / f"{stem}_{job_id}.json"

            # Registration stays under the lifecycle lock so shutdown observes
            # either a fully registered job or no job at all.
            metadata = {
                "job_id": job_id,
                "job_name": job_name or f"job_{job_id}",
                "script": absolute_script_path,
                "args": args,
                "status": JobStatus.PENDING.value,
                "submitted_at": datetime.now(timezone.utc).isoformat(),
                "started_at": None,
                "completed_at": None,
                "error": None,
                "owner_pid": os.getpid(),
                "owner_identity": self._process_identity(os.getpid()),
                "process_group_pid": None,
                "process_group_identity": None,
                "cancel_requested": False,
                "output_dir": (
                    str(resolved_output_dir) if resolved_output_dir else None
                ),
                "output_file": (
                    str(published_output_file) if published_output_file else None
                ),
                "staging_paths": staged_paths,
            }

            self._save_metadata(job_id, metadata)
            self._start_job(
                job_id,
                absolute_script_path,
                args,
                job_dir,
            )

            response = {
                "status": "submitted",
                "job_id": job_id,
                "message": (
                    f"Job submitted. Use get_job_status('{job_id}') "
                    "to check progress."
                ),
            }
            if published_output_file is not None:
                response["output_file"] = str(published_output_file)
            return response

    def _start_job(self, job_id: str, script_path: str, args: Dict, job_dir: Path):
        """Start job execution in background thread."""
        def run_job():
            process = None
            try:
                if not self._begin_job(job_id):
                    self._cleanup_staging(job_id)
                    return

                # Build command
                cmd = [sys.executable, script_path]
                for key, value in args.items():
                    if value is not None:
                        if isinstance(value, list):
                            # Handle list arguments (e.g., for batch processing)
                            cmd.extend([f"--{key}", ",".join(str(v) for v in value)])
                        else:
                            cmd.extend([f"--{key}", str(value)])

                # Set output paths
                output_file = resolve_job_file(job_dir, "output.json")
                cmd.extend(["--output", str(output_file)])

                # Run script
                log_file = resolve_job_file(job_dir, "job.log")
                job_environment = os.environ.copy()
                job_environment[INTERNAL_OUTPUT_ROOT_ENV] = str(job_dir.resolve())
                with open(log_file, 'w') as log:
                    process = self._spawn_job(
                        job_id,
                        cmd,
                        log,
                        job_environment,
                        Path(script_path).parent.parent,
                    )
                    if process is None:
                        self._cleanup_staging(job_id)
                        return

                    if self._is_cancel_requested(job_id):
                        terminated, error = self._terminate_process_group(
                            process,
                            job_id=job_id,
                        )
                        if not terminated:
                            self._record_cancel_failure(job_id, error)
                    process.wait()
                    self._unregister_reaped_process(job_id, process)
                    publish_error = None
                    try:
                        self._publish_job_output(job_id, process.returncode)
                    except Exception as exc:
                        publish_error = f"Could not publish job output: {exc}"
                        logger.error(f"Job {job_id}: {publish_error}")
                    self._cleanup_staging(job_id)
                    self._finalize_job(
                        job_id,
                        process.returncode,
                        error=publish_error,
                    )
            except Exception as e:
                logger.error(f"Job {job_id} failed: {e}")
                self._cleanup_staging(job_id)
                self._finalize_job(job_id, None, error=str(e))
            finally:
                if process is not None and process.poll() is None:
                    self._terminate_process_group(process, job_id=job_id)
                self._cleanup_worker(job_id)
                self._cleanup_staging(job_id)

        thread = threading.Thread(target=run_job, daemon=True)
        with self._state_lock:
            try:
                thread.start()
                self._job_threads[job_id] = thread
            except Exception:
                self._job_threads.pop(job_id, None)
                raise

    def _begin_job(self, job_id: str) -> bool:
        """Move a pending job to running unless it was cancelled first."""
        with self._state_lock:
            metadata = self._load_metadata(job_id)
            if not metadata:
                return False

            cancel_requested = (
                job_id in self._cancel_requested
                or bool(metadata.get("cancel_requested"))
            )
            if cancel_requested:
                metadata["cancel_requested"] = True
                metadata["status"] = JobStatus.CANCELLED.value
                metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
                metadata["error"] = None
                self._save_metadata(job_id, metadata)
                return False

            if self._shutting_down or job_id in self._shutdown_requested:
                metadata["status"] = JobStatus.FAILED.value
                metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
                metadata["error"] = "Job interrupted by manager shutdown"
                self._save_metadata(job_id, metadata)
                return False

            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = datetime.now(timezone.utc).isoformat()
            metadata["owner_pid"] = os.getpid()
            metadata["owner_identity"] = self._process_identity(os.getpid())
            self._save_metadata(job_id, metadata)
            return True

    def _spawn_job(
        self,
        job_id: str,
        cmd: list[str],
        log,
        job_environment: Dict[str, str],
        cwd: Path,
    ) -> Optional[subprocess.Popen]:
        """Spawn a job process group and persist its process-group PID."""
        popen_options: Dict[str, Any] = {}
        if os.name == "posix":
            popen_options["start_new_session"] = True

        with self._state_lock:
            if self._shutting_down or job_id in self._shutdown_requested:
                self._mark_shutdown_interrupted(job_id)
                return None
            if (
                job_id in self._cancel_requested
                or self._metadata_cancel_requested(job_id)
            ):
                self._mark_cancelled(job_id)
                return None

            process = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=str(cwd),
                env=job_environment,
                **popen_options,
            )
            process_group_identity = self._process_identity(process.pid)

            try:
                self._running_jobs[job_id] = process
                metadata = self._load_metadata(job_id)
                if metadata is None:
                    metadata = {}
                metadata["process_group_pid"] = process.pid
                metadata["process_group_identity"] = process_group_identity
                metadata["owner_pid"] = os.getpid()
                metadata["owner_identity"] = self._process_identity(
                    os.getpid()
                )
                metadata["cancel_requested"] = False
                self._save_metadata(job_id, metadata)
            except Exception:
                self._running_jobs.pop(job_id, None)
                terminated, termination_error = self._terminate_process_group(
                    process,
                    process_group_pid=process.pid,
                    expected_identity=process_group_identity,
                )
                if not terminated:
                    logger.error(
                        f"Could not clean up spawned process group for job "
                        f"{job_id}: {termination_error}"
                    )
                raise
            return process

    def _unregister_reaped_process(
        self,
        job_id: str,
        process: subprocess.Popen,
    ) -> None:
        """Remove a reaped process before publishing its terminal result."""
        with self._state_lock:
            if self._running_jobs.get(job_id) is process:
                self._running_jobs.pop(job_id, None)

    @staticmethod
    def _safe_output_stem(value: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
        return (stem[:64] or "job")

    def _confined_staging_root(self) -> Path:
        return (self.jobs_dir / STAGING_DIRECTORY_NAME).resolve()

    def create_staging_directory(self, prefix: str = "batch_") -> Path:
        """Create a controller staging directory confined to the jobs root."""
        staging_root = self._confined_staging_root()
        staging_root.mkdir(parents=True, exist_ok=True)
        return Path(
            tempfile.mkdtemp(prefix=prefix, dir=staging_root)
        ).resolve()

    def _publish_job_output(
        self,
        job_id: str,
        returncode: Optional[int],
    ) -> None:
        """Copy the job-private output to its requested public destination."""
        metadata = self._load_metadata(job_id)
        if not metadata:
            return

        destination_value = metadata.get("output_file")
        if not destination_value:
            return

        job_dir = resolve_job_directory(self.jobs_dir, job_id)
        source = resolve_job_file(job_dir, "output.json")
        if not source.exists():
            if returncode == 0:
                raise FileNotFoundError("Job output file was not created")
            return

        destination = Path(destination_value)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _cleanup_staging(self, job_id: str) -> None:
        """Remove controller-owned staging paths after a terminal job."""
        try:
            metadata = self._load_metadata(job_id) or {}
        except Exception as exc:
            logger.warning(f"Could not load staging paths for job {job_id}: {exc}")
            return
        self.cleanup_staging_paths(metadata.get("staging_paths") or [])

    def cleanup_staging_paths(self, staging_paths: list[str]) -> None:
        """Remove staging paths only when they remain under the owned root."""
        staging_root = self._confined_staging_root()
        for path_value in sorted(
            staging_paths,
            key=lambda item: len(Path(item).parts),
            reverse=True,
        ):
            path = Path(path_value)
            try:
                resolved_path = path.resolve(strict=False)
                if resolved_path == staging_root:
                    raise ValueError("refusing to remove the staging root")
                resolved_path.relative_to(staging_root)
            except (OSError, ValueError):
                logger.warning(
                    f"Refusing to remove unconfined staging path {path}"
                )
                continue
            try:
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(f"Could not remove staging path {path}: {exc}")

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job using a stable response envelope."""
        try:
            job_dir = resolve_job_directory(self.jobs_dir, job_id)
            metadata = self._load_metadata(job_id, job_dir)
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        result = {
            "status": "success",
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "job_status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at")
        }
        if metadata.get("output_file"):
            result["output_file"] = metadata["output_file"]

        if metadata["status"] == JobStatus.FAILED.value:
            result["error"] = metadata.get("error")

        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """Get results of a completed job."""
        try:
            job_dir = resolve_job_directory(self.jobs_dir, job_id)
            metadata = self._load_metadata(job_id, job_dir)
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        if metadata["status"] != JobStatus.COMPLETED.value:
            response = {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}"
            }
            if metadata.get("output_file"):
                response["output_file"] = metadata["output_file"]
            return response

        # Load output
        try:
            output_file = resolve_job_file(job_dir, "output.json")
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if output_file.exists():
            with open(output_file) as f:
                result = json.load(f)
            response = {"status": "success", "result": result}
            if metadata.get("output_file"):
                response["output_file"] = metadata["output_file"]
            return response
        else:
            return {"status": "error", "error": "Output file not found"}

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job."""
        if isinstance(tail, bool) or not isinstance(tail, int) or tail < 0:
            return {
                "status": "error",
                "error": "tail must be a nonnegative integer",
            }

        try:
            job_dir = resolve_job_directory(self.jobs_dir, job_id)
            log_file = resolve_job_file(job_dir, "job.log")
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}

        with open(log_file) as f:
            lines = f.readlines()

        return {
            "status": "success",
            "job_id": job_id,
            "log_lines": lines[-tail:] if tail else lines,
            "total_lines": len(lines)
        }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a running job."""
        try:
            job_dir = resolve_job_directory(self.jobs_dir, job_id)
            meta_file = resolve_job_file(job_dir, "metadata.json")
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        with self._state_lock:
            process = self._running_jobs.get(job_id)
            thread = self._job_threads.get(job_id)
            if process is None and thread is None:
                return {"status": "error", "error": f"Job {job_id} not running"}

            self._cancel_requested.add(job_id)
            self._cancel_failures.pop(job_id, None)
            try:
                metadata = self._read_metadata_file(meta_file)
            except Exception as exc:
                logger.warning(f"Could not read metadata for job {job_id}: {exc}")
                metadata = None

            if metadata:
                metadata["cancel_requested"] = True
                metadata["status"] = JobStatus.CANCELLED.value
                metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
                metadata["error"] = None
                try:
                    self._write_metadata_file(meta_file, metadata)
                except Exception as exc:
                    logger.warning(
                        f"Could not update metadata for cancelled job {job_id}: {exc}"
                    )

        if process is not None:
            terminated, termination_error = self._terminate_process_group(
                process,
                job_id=job_id,
            )
            if not terminated:
                self._record_cancel_failure(job_id, termination_error)
                return {
                    "status": "error",
                    "error": (
                        f"Could not terminate process group for job {job_id}: "
                        f"{termination_error}"
                    ),
                }
            self._mark_cancelled(job_id)
            return {"status": "success", "message": f"Job {job_id} cancelled"}

        # Cancellation can win before the worker has spawned its process.
        # Wait for the worker to observe the request and finish its terminal write.
        wait_seconds = (
            self.termination_grace_seconds
            + self.termination_kill_wait_seconds
            + 1.0
        )
        thread.join(timeout=wait_seconds)
        if thread.is_alive():
            error = "Cancellation timed out before the job process group exited"
            self._record_cancel_failure(job_id, error)
            return {"status": "error", "error": error}
        if job_id in self._cancel_failures:
            return {
                "status": "error",
                "error": self._cancel_failures[job_id],
            }
        self._mark_cancelled(job_id)
        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def shutdown(self) -> Dict[str, Any]:
        """Terminate all managed process groups and wait for workers."""
        with self._state_lock:
            self._shutting_down = True
            running_jobs = list(self._running_jobs.items())
            threads = list(self._job_threads.items())
            for job_id, _ in running_jobs:
                self._shutdown_requested.add(job_id)
                self._mark_shutdown_interrupted(job_id)
            for job_id, _ in threads:
                self._shutdown_requested.add(job_id)
                if job_id not in self._running_jobs:
                    self._mark_shutdown_interrupted(job_id)

        terminated_job_ids: list[str] = []
        errors: Dict[str, str] = {}
        for job_id, process in running_jobs:
            terminated, error = self._terminate_process_group(
                process,
                job_id=job_id,
            )
            if terminated:
                terminated_job_ids.append(job_id)
            else:
                errors[job_id] = error or "process group did not exit"

        deadline = (
            time.monotonic()
            + self.termination_grace_seconds
            + self.termination_kill_wait_seconds
            + 1.0
        )
        for job_id, thread in threads:
            if thread is threading.current_thread():
                continue
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                errors.setdefault(
                    job_id,
                    "job worker did not stop during shutdown",
                )

        with self._state_lock:
            for job_id, _ in threads:
                self._mark_shutdown_interrupted(job_id)
                self._job_threads.pop(job_id, None)

        if errors:
            return {
                "status": "error",
                "terminated_job_ids": terminated_job_ids,
                "errors": errors,
            }
        return {
            "status": "success",
            "terminated_job_ids": terminated_job_ids,
            "errors": {},
        }

    def _finalize_job(
        self,
        job_id: str,
        returncode: Optional[int],
        error: Optional[str] = None,
    ) -> None:
        """Write one terminal state without overwriting cancellation/shutdown."""
        with self._state_lock:
            try:
                metadata = self._load_metadata(job_id) or {}
            except Exception as exc:
                logger.warning(f"Could not finalize metadata for job {job_id}: {exc}")
                metadata = None

            if metadata is not None:
                cancel_requested = (
                    job_id in self._cancel_requested
                    or bool(metadata.get("cancel_requested"))
                )
                if job_id in self._cancel_failures:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = self._cancel_failures[job_id]
                elif cancel_requested:
                    metadata["cancel_requested"] = True
                    metadata["status"] = JobStatus.CANCELLED.value
                    metadata["error"] = None
                elif job_id in self._shutdown_requested or self._shutting_down:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = "Job interrupted by manager shutdown"
                elif error is not None:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = error
                elif returncode == 0:
                    metadata["status"] = JobStatus.COMPLETED.value
                    metadata["error"] = None
                else:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = f"Process exited with code {returncode}"

                metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
                try:
                    self._save_metadata(job_id, metadata)
                except Exception as exc:
                    logger.warning(
                        f"Could not save final metadata for job {job_id}: {exc}"
                    )

            self._running_jobs.pop(job_id, None)
            if self._job_threads.get(job_id) is threading.current_thread():
                self._job_threads.pop(job_id, None)
            self._cancel_requested.discard(job_id)
            self._cancel_failures.pop(job_id, None)

    def _cleanup_worker(self, job_id: str) -> None:
        """Remove the current worker from the in-memory lifecycle maps."""
        with self._state_lock:
            if self._job_threads.get(job_id) is threading.current_thread():
                self._job_threads.pop(job_id, None)
                self._cancel_requested.discard(job_id)
                self._cancel_failures.pop(job_id, None)

    def _mark_cancelled(self, job_id: str) -> None:
        """Persist cancellation after the process group has exited."""
        with self._state_lock:
            try:
                metadata = self._load_metadata(job_id)
            except Exception as exc:
                logger.warning(f"Could not mark job {job_id} cancelled: {exc}")
                return
            if not metadata:
                return
            metadata["cancel_requested"] = True
            metadata["status"] = JobStatus.CANCELLED.value
            metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
            metadata["error"] = None
            try:
                self._save_metadata(job_id, metadata)
            except Exception as exc:
                logger.warning(f"Could not mark job {job_id} cancelled: {exc}")

    def _mark_shutdown_interrupted(self, job_id: str) -> None:
        """Persist shutdown interruption without extending terminal timestamps."""
        with self._state_lock:
            try:
                metadata = self._load_metadata(job_id)
            except Exception as exc:
                logger.warning(
                    f"Could not mark job {job_id} interrupted: {exc}"
                )
                return
            if not metadata or metadata.get("status") in TERMINAL_JOB_STATUSES:
                return
            metadata["status"] = JobStatus.FAILED.value
            metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
            metadata["error"] = "Job interrupted by manager shutdown"
            try:
                self._save_metadata(job_id, metadata)
            except Exception as exc:
                logger.warning(f"Could not mark job {job_id} interrupted: {exc}")

    def _is_cancel_requested(self, job_id: str) -> bool:
        with self._state_lock:
            if job_id in self._cancel_requested:
                return True
            return self._metadata_cancel_requested(job_id)

    def _metadata_cancel_requested(self, job_id: str) -> bool:
        metadata = self._load_metadata(job_id) or {}
        return bool(metadata.get("cancel_requested"))

    def _record_cancel_failure(self, job_id: str, error: Optional[str]) -> None:
        message = error or "Could not terminate the job process group"
        with self._state_lock:
            self._cancel_failures[job_id] = message
            try:
                metadata = self._load_metadata(job_id)
            except Exception:
                metadata = None
            if metadata:
                metadata["status"] = JobStatus.FAILED.value
                metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
                metadata["error"] = message
                try:
                    self._save_metadata(job_id, metadata)
                except Exception:
                    pass

    def _terminate_process_group(
        self,
        process: subprocess.Popen,
        process_group_pid: Optional[int] = None,
        *,
        job_id: Optional[str] = None,
        expected_identity: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Terminate a process group with SIGTERM, then SIGKILL on timeout."""
        group_pid = process_group_pid
        if group_pid is None:
            group_pid = getattr(process, "pid", None)

        if os.name == "posix" and group_pid is not None:
            try:
                group_pid = int(group_pid)
            except (TypeError, ValueError):
                return False, f"Invalid process group PID: {group_pid!r}"
            if expected_identity is None and job_id is not None:
                expected_identity = self._persisted_process_group_identity(
                    job_id,
                    group_pid,
                )
            return self._terminate_posix_group(
                group_pid,
                process,
                expected_identity=expected_identity,
            )

        return self._terminate_process_handle(process)

    def _persisted_process_group_identity(
        self,
        job_id: str,
        process_group_pid: int,
    ) -> Optional[Dict[str, Any]]:
        """Return the persisted identity only when it belongs to this group."""
        try:
            metadata = self._load_metadata(job_id) or {}
        except Exception:
            return None
        try:
            persisted_pid = int(metadata.get("process_group_pid"))
        except (TypeError, ValueError):
            return None
        if persisted_pid != process_group_pid:
            return None
        return self._normalize_identity(metadata.get("process_group_identity"))

    def _terminate_posix_group(
        self,
        process_group_pid: int,
        process: Optional[subprocess.Popen],
        *,
        expected_identity: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        if process_group_pid <= 1:
            return False, f"Refusing to signal process group {process_group_pid}"
        if process_group_pid == os.getpgrp():
            return False, (
                f"Refusing to signal the manager's own process group "
                f"{process_group_pid}"
            )

        verification = self._process_group_signal_status(
            process_group_pid,
            expected_identity,
        )
        if verification == "gone":
            return True, None
        if verification != "verified":
            return False, (
                f"process group {process_group_pid} identity could not be "
                "verified; process group not signaled"
            )

        try:
            os.killpg(process_group_pid, signal.SIGTERM)
        except ProcessLookupError:
            return True, None
        except OSError as exc:
            return False, f"SIGTERM failed: {exc}"

        if self._wait_for_group_exit(
            process_group_pid,
            process,
            self.termination_grace_seconds,
        ):
            return True, None

        verification = self._process_group_signal_status(
            process_group_pid,
            expected_identity,
        )
        if verification == "gone":
            return True, None
        if verification != "verified":
            return False, (
                f"process group {process_group_pid} identity could not be "
                "verified before SIGKILL; process group not signaled"
            )

        try:
            os.killpg(process_group_pid, signal.SIGKILL)
        except ProcessLookupError:
            return True, None
        except OSError as exc:
            return False, f"SIGKILL failed: {exc}"

        if self._wait_for_group_exit(
            process_group_pid,
            process,
            self.termination_kill_wait_seconds,
        ):
            return True, None
        return False, (
            f"process group {process_group_pid} did not exit after SIGKILL"
        )

    def _process_group_signal_status(
        self,
        process_group_pid: int,
        expected_identity: Optional[Dict[str, Any]],
    ) -> str:
        """Classify a group as gone, original, or unsafe to signal."""
        if not self._process_group_exists(process_group_pid):
            return "gone"
        normalized_expected = self._normalize_identity(expected_identity)
        if normalized_expected is None:
            return "unverified"

        status = self._identity_status(
            process_group_pid,
            normalized_expected,
        )
        if status == "matched":
            return "verified"
        if status == "unverified":
            # A group can outlive its reaped leader. The group ID cannot be
            # reused while members remain, so this is the original group.
            if self._process_identity(process_group_pid) is None:
                return "verified"
        return "unverified"

    def _wait_for_group_exit(
        self,
        process_group_pid: int,
        process: Optional[subprocess.Popen],
        timeout_seconds: float,
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while True:
            if process is not None:
                try:
                    process.poll()
                except Exception:
                    pass
            if not self._process_group_exists(process_group_pid):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(PROCESS_POLL_INTERVAL_SECONDS, remaining))

    @staticmethod
    def _process_group_exists(process_group_pid: int) -> bool:
        try:
            os.killpg(process_group_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def _terminate_process_handle(
        self,
        process: subprocess.Popen,
    ) -> Tuple[bool, Optional[str]]:
        """Portable fallback, also used by lightweight test doubles."""
        try:
            process.terminate()
        except Exception as exc:
            return False, f"terminate failed: {exc}"

        wait = getattr(process, "wait", None)
        if wait is None:
            return True, None
        try:
            wait(timeout=self.termination_grace_seconds)
            return True, None
        except subprocess.TimeoutExpired:
            pass
        except TypeError:
            # Test doubles may expose wait() without timeout support.
            wait()
            return True, None
        except Exception as exc:
            return False, f"wait failed: {exc}"

        kill = getattr(process, "kill", None)
        if kill is None:
            return False, "process did not exit and has no kill method"
        try:
            kill()
            wait(timeout=self.termination_kill_wait_seconds)
            return True, None
        except Exception as exc:
            return False, f"SIGKILL fallback failed: {exc}"

    def _reconcile_stale_jobs(self) -> None:
        """Fail active jobs whose owning manager process is gone."""
        try:
            job_dirs = list(self.jobs_dir.iterdir())
        except OSError as exc:
            logger.warning(f"Could not scan jobs directory for reconciliation: {exc}")
            return

        for job_dir in job_dirs:
            if not job_dir.is_dir():
                continue
            try:
                resolved_job_dir = resolve_job_directory(
                    self.jobs_dir,
                    job_dir.name,
                )
                metadata_path = resolve_job_file(
                    resolved_job_dir,
                    "metadata.json",
                )
                metadata = self._read_metadata_file(metadata_path)
            except Exception:
                continue
            if not metadata:
                continue
            if metadata.get("status") not in ACTIVE_JOB_STATUSES:
                continue

            owner_pid = metadata.get("owner_pid")
            owner_identity = metadata.get("owner_identity")
            owner_status = self._owner_identity_status(
                owner_pid,
                owner_identity,
            )
            if owner_status == "live":
                continue

            cleanup_error = None
            if owner_status == "unverified":
                cleanup_error = (
                    "owner process identity is missing or unverifiable; "
                    "process group not signaled"
                )
            else:
                process_group_pid = metadata.get("process_group_pid")
                if process_group_pid is not None:
                    if os.name == "posix":
                        try:
                            group_pid = int(process_group_pid)
                        except (TypeError, ValueError):
                            terminated = False
                            cleanup_error = (
                                f"invalid process group PID {process_group_pid!r}"
                            )
                        else:
                            if not self._process_group_exists(group_pid):
                                terminated = True
                            elif self._identity_status(
                                group_pid,
                                metadata.get("process_group_identity"),
                            ) != "matched":
                                terminated = False
                                cleanup_error = (
                                    "process group identity could not be "
                                    "verified; process group not signaled"
                                )
                            else:
                                terminated, cleanup_error = (
                                    self._terminate_posix_group(
                                        group_pid,
                                        None,
                                        expected_identity=metadata.get(
                                            "process_group_identity"
                                        ),
                                    )
                                )
                    else:
                        cleanup_error = (
                            "cannot signal a persisted process group "
                            "on this platform"
                        )
                        terminated = False
                    if not terminated and cleanup_error is None:
                        cleanup_error = "process group did not exit"

            if owner_status == "dead":
                error = (
                    f"Job interrupted: owner process {owner_pid} "
                    "is no longer running"
                )
            else:
                error = (
                    f"Job interrupted: owner process {owner_pid} "
                    "could not be verified"
                )
            if cleanup_error:
                error = f"{error}; process-group cleanup failed: {cleanup_error}"
            metadata["status"] = JobStatus.FAILED.value
            metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
            metadata["error"] = error
            try:
                self._write_metadata_file(metadata_path, metadata)
            except Exception as exc:
                logger.warning(
                    f"Could not reconcile metadata for job {job_dir.name}: {exc}"
                )
            else:
                self.cleanup_staging_paths(
                    metadata.get("staging_paths") or []
                )

    @classmethod
    def _owner_identity_status(cls, pid: Any, expected_identity: Any) -> str:
        if not cls._pid_exists(pid):
            return "dead"
        status = cls._identity_status(
            pid,
            expected_identity,
            require_live=True,
        )
        if status == "matched":
            return "live"
        if status == "mismatched":
            return "reused"
        if status == "dead":
            return "dead"
        return "unverified"

    @classmethod
    def _identity_status(
        cls,
        pid: Any,
        expected_identity: Any,
        *,
        require_live: bool = False,
    ) -> str:
        current_identity = cls._process_identity(pid)
        normalized_expected = cls._normalize_identity(expected_identity)
        if current_identity is None or normalized_expected is None:
            return "unverified"
        if (
            require_live
            and not cls._pid_exists(pid)
        ):
            return "dead"
        if current_identity == normalized_expected:
            return "matched"
        return "mismatched"

    @staticmethod
    def _process_identity(pid: Any) -> Optional[Dict[str, Any]]:
        try:
            process_id = int(pid)
        except (TypeError, ValueError):
            return None
        if process_id <= 0:
            return None

        try:
            boot_id = PROCESS_BOOT_ID_PATH.read_text().strip()
        except OSError:
            return None
        if not boot_id:
            return None

        process_stat = JobManager._read_process_stat(process_id)
        if process_stat is None:
            return None
        _, start_time_ticks = process_stat
        return {
            "boot_id": boot_id,
            "pid": process_id,
            "start_time_ticks": start_time_ticks,
        }

    @staticmethod
    def _normalize_identity(identity: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(identity, dict):
            return None
        try:
            normalized = {
                "boot_id": str(identity["boot_id"]),
                "pid": int(identity["pid"]),
                "start_time_ticks": int(identity["start_time_ticks"]),
            }
        except (KeyError, TypeError, ValueError):
            return None
        if normalized["pid"] <= 0 or normalized["start_time_ticks"] < 0:
            return None
        if not normalized["boot_id"]:
            return None
        return normalized

    @staticmethod
    def _read_process_stat(pid: int) -> Optional[Tuple[str, int]]:
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return None
        _, separator, remainder = stat_text.rpartition(")")
        if not separator:
            return None
        fields = remainder.split()
        if len(fields) <= 19:
            return None
        try:
            return fields[0], int(fields[19])
        except ValueError:
            return None

    @classmethod
    def _pid_exists(cls, pid: Any) -> bool:
        try:
            process_id = int(pid)
        except (TypeError, ValueError):
            return False
        if process_id <= 0:
            return False
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

        process_stat = cls._read_process_stat(process_id)
        if process_stat is not None:
            return process_stat[0] != "Z"
        return True

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List all jobs, optionally filtered by status."""
        if status is not None and status not in VALID_JOB_STATUSES:
            allowed = ", ".join(sorted(VALID_JOB_STATUSES))
            return {
                "status": "error",
                "error": (
                    f"invalid job status {status!r}; expected one of: {allowed}"
                ),
            }

        jobs = []
        for job_dir in self.jobs_dir.iterdir():
            if job_dir.is_dir():
                try:
                    resolved_job_dir = resolve_job_directory(
                        self.jobs_dir,
                        job_dir.name,
                    )
                    metadata = self._load_metadata(
                        job_dir.name,
                        resolved_job_dir,
                    )
                except PathPolicyError:
                    continue
                if metadata:
                    if status is None or metadata["status"] == status:
                        jobs.append({
                            "job_id": metadata["job_id"],
                            "job_name": metadata.get("job_name"),
                            "status": metadata["status"],
                            "submitted_at": metadata.get("submitted_at")
                        })

        return {"status": "success", "jobs": jobs, "total": len(jobs)}

    def cleanup_jobs(
        self,
        max_age_days: float = 7.0,
        apply: bool = False,
    ) -> Dict[str, Any]:
        """List or remove terminal jobs older than a retention window."""
        if (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, (int, float))
            or not math.isfinite(float(max_age_days))
            or max_age_days < 0
        ):
            return {
                "status": "error",
                "error": "max_age_days must be a finite nonnegative number",
            }

        cutoff = datetime.now(timezone.utc) - timedelta(days=float(max_age_days))
        candidates = []
        skipped = []

        for job_dir in sorted(self.jobs_dir.iterdir(), key=lambda p: p.name):
            if (
                job_dir.is_symlink()
                or not job_dir.is_dir()
                or job_dir.name == STAGING_DIRECTORY_NAME
            ):
                continue
            try:
                resolved_job_dir = resolve_job_directory(
                    self.jobs_dir,
                    job_dir.name,
                )
                if resolved_job_dir.parent != self.jobs_dir.resolve():
                    skipped.append(
                        {
                            "job_id": job_dir.name,
                            "reason": "job directory is not a direct child",
                        }
                    )
                    continue
                metadata = self._load_metadata(
                    job_dir.name,
                    resolved_job_dir,
                )
            except Exception as exc:
                skipped.append({"job_id": job_dir.name, "reason": str(exc)})
                continue
            if not metadata:
                continue
            if metadata.get("status") not in TERMINAL_JOB_STATUSES:
                skipped.append(
                    {"job_id": job_dir.name, "reason": "job is not terminal"}
                )
                continue

            timestamp_text = metadata.get("completed_at") or metadata.get(
                "submitted_at"
            )
            try:
                timestamp = datetime.fromisoformat(str(timestamp_text))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.astimezone()
                timestamp = timestamp.astimezone(timezone.utc)
            except (TypeError, ValueError):
                skipped.append(
                    {"job_id": job_dir.name, "reason": "missing or invalid timestamp"}
                )
                continue

            if timestamp < cutoff:
                candidates.append(job_dir.name)
            else:
                skipped.append(
                    {"job_id": job_dir.name, "reason": "within retention window"}
                )

        removed = []
        errors = []
        if apply:
            for job_id in candidates:
                try:
                    job_path = self.jobs_dir / job_id
                    if job_path.is_symlink():
                        raise ValueError("job directory became a symlink")
                    resolved = resolve_job_directory(self.jobs_dir, job_id)
                    if resolved.parent != self.jobs_dir.resolve():
                        raise ValueError("job directory is not a direct child")
                    shutil.rmtree(resolved)
                    removed.append(job_id)
                except Exception as exc:
                    errors.append({"job_id": job_id, "error": str(exc)})

        return {
            "status": "success" if not errors else "partial",
            "dry_run": not apply,
            "max_age_days": float(max_age_days),
            "cutoff": cutoff.isoformat(),
            "candidates": candidates,
            "removed": removed,
            "skipped": skipped,
            "errors": errors,
        }

    def _save_metadata(self, job_id: str, metadata: Dict):
        """Save job metadata to disk."""
        job_dir = resolve_job_directory(self.jobs_dir, job_id)
        meta_file = resolve_job_file(job_dir, "metadata.json")
        self._write_metadata_file(meta_file, metadata)

    def _load_metadata(
        self,
        job_id: str,
        job_dir: Optional[Path] = None,
    ) -> Optional[Dict]:
        """Load job metadata from disk."""
        job_dir = job_dir or resolve_job_directory(self.jobs_dir, job_id)
        meta_file = resolve_job_file(job_dir, "metadata.json")
        return self._read_metadata_file(meta_file)

    @staticmethod
    def _read_metadata_file(meta_file: Path) -> Optional[Dict]:
        """Read metadata from an already confined file path."""
        try:
            with open(meta_file) as f:
                metadata = json.load(f)
                return metadata if isinstance(metadata, dict) else None
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return None

    @staticmethod
    def _write_metadata_file(meta_file: Path, metadata: Dict):
        """Write metadata to an already confined file path."""
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=meta_file.parent,
                prefix=f".{meta_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(metadata, temporary, indent=2)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, meta_file)
            temporary_path = None
            _fsync_directory(meta_file.parent)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

# Global job manager instance
job_manager = JobManager()
