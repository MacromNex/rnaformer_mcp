"""Job management for long-running tasks."""

import uuid
import json
import os
import subprocess
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from enum import Enum
from loguru import logger
from path_policy import (
    INTERNAL_OUTPUT_ROOT_ENV,
    PathPolicyError,
    resolve_job_directory,
    resolve_job_file,
)

class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class JobManager:
    """Manages asynchronous job execution."""

    def __init__(self, jobs_dir: Path = None):
        self.jobs_dir = jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._running_jobs: Dict[str, subprocess.Popen] = {}

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None
    ) -> Dict[str, Any]:
        """Submit a new job for background execution.

        Args:
            script_path: Path to the script to run
            args: Arguments to pass to the script
            job_name: Optional name for the job

        Returns:
            Dict with job_id and status
        """
        job_id = str(uuid.uuid4())[:8]
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Save job metadata
        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": script_path,
            "args": args,
            "status": JobStatus.PENDING.value,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None
        }

        self._save_metadata(job_id, metadata)

        # Start job in background
        self._start_job(job_id, script_path, args, job_dir)

        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress."
        }

    def _start_job(self, job_id: str, script_path: str, args: Dict, job_dir: Path):
        """Start job execution in background thread."""
        def run_job():
            metadata = self._load_metadata(job_id)
            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)

            try:
                # Build command
                cmd = ["python", script_path]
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
                    process = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=str(Path(script_path).parent.parent),
                        env=job_environment,
                    )
                    self._running_jobs[job_id] = process
                    process.wait()

                # Update status
                if process.returncode == 0:
                    metadata["status"] = JobStatus.COMPLETED.value
                else:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = f"Process exited with code {process.returncode}"

            except Exception as e:
                metadata["status"] = JobStatus.FAILED.value
                metadata["error"] = str(e)
                logger.error(f"Job {job_id} failed: {e}")

            finally:
                metadata["completed_at"] = datetime.now().isoformat()
                self._save_metadata(job_id, metadata)
                self._running_jobs.pop(job_id, None)

        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job."""
        try:
            job_dir = resolve_job_directory(self.jobs_dir, job_id)
            metadata = self._load_metadata(job_id, job_dir)
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at")
        }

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
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}"
            }

        # Load output
        try:
            output_file = resolve_job_file(job_dir, "output.json")
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if output_file.exists():
            with open(output_file) as f:
                result = json.load(f)
            return {"status": "success", "result": result}
        else:
            return {"status": "error", "error": "Output file not found"}

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job."""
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
        except PathPolicyError as exc:
            return {"status": "error", "error": str(exc)}

        if job_id in self._running_jobs:
            try:
                meta_file = resolve_job_file(job_dir, "metadata.json")
            except PathPolicyError as exc:
                return {"status": "error", "error": str(exc)}

            try:
                metadata = self._read_metadata_file(meta_file)
            except (OSError, ValueError) as exc:
                logger.warning(f"Could not read metadata for job {job_id}: {exc}")
                metadata = None

            self._running_jobs[job_id].terminate()
            if metadata:
                metadata["status"] = JobStatus.CANCELLED.value
                metadata["completed_at"] = datetime.now().isoformat()
                try:
                    self._write_metadata_file(meta_file, metadata)
                except OSError as exc:
                    logger.warning(
                        f"Could not update metadata for cancelled job {job_id}: {exc}"
                    )
            return {"status": "success", "message": f"Job {job_id} cancelled"}

        return {"status": "error", "error": f"Job {job_id} not running"}

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List all jobs, optionally filtered by status."""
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
        if meta_file.exists():
            with open(meta_file) as f:
                metadata = json.load(f)
                return metadata if isinstance(metadata, dict) else None
        return None

    @staticmethod
    def _write_metadata_file(meta_file: Path, metadata: Dict):
        """Write metadata to an already confined file path."""
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)

# Global job manager instance
job_manager = JobManager()
