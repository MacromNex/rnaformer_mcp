"""Shared filesystem confinement policy for outputs and job operations."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Union


OUTPUT_ROOT_ENV = "RNAFORMER_OUTPUT_ROOT"
INTERNAL_OUTPUT_ROOT_ENV = "RNAFORMER_INTERNAL_OUTPUT_ROOT"

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _PROJECT_ROOT / "outputs"
_JOB_ID_PATTERN = re.compile(r"[0-9a-f]{8}")

PathValue = Union[str, os.PathLike[str]]


class PathPolicyError(ValueError):
    """Raised when a caller-controlled path violates the path policy."""


def get_output_root() -> Path:
    """Return the configured output root, defaulting to the project outputs dir."""
    configured = os.environ.get(OUTPUT_ROOT_ENV)
    root = Path(configured).expanduser() if configured else _DEFAULT_OUTPUT_ROOT
    return root.resolve()


def _path_text(path: PathValue, label: str) -> str:
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise PathPolicyError(f"{label} must be a filesystem path") from exc
    if not isinstance(raw_path, str):
        raise PathPolicyError(f"{label} must be a text filesystem path")
    if "\x00" in raw_path:
        raise PathPolicyError(f"{label} contains an invalid null byte")
    return raw_path


def _is_absolute_path(raw_path: str) -> bool:
    posix_path = PurePosixPath(raw_path)
    windows_path = PureWindowsPath(raw_path)
    return (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
    )


def _has_parent_segment(raw_path: str) -> bool:
    return (
        ".." in PurePosixPath(raw_path).parts
        or ".." in PureWindowsPath(raw_path).parts
    )


def _resolve_within(root: Path, path: Path, label: str) -> Path:
    root = root.resolve()
    candidate = path.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PathPolicyError(f"{label} must remain within {root}") from exc
    return candidate


def resolve_output_path(path: PathValue) -> Path:
    """Resolve a caller output path and confine it to the configured output root.

    Job subprocesses receive a private internal root from JobManager. Only in
    that trusted context are absolute paths accepted, and they must still stay
    inside the private job directory.
    """
    raw_path = _path_text(path, "Output path")
    internal_root = os.environ.get(INTERNAL_OUTPUT_ROOT_ENV)
    if internal_root:
        root = Path(internal_root).expanduser().resolve()
    else:
        root = get_output_root()
        if _is_absolute_path(raw_path):
            raise PathPolicyError("Output path must be relative")

    if _has_parent_segment(raw_path):
        raise PathPolicyError("Output path must not contain '..' segments")

    requested = Path(raw_path)
    if internal_root and requested.is_absolute():
        candidate = requested
    else:
        candidate = root / requested
    return _resolve_within(root, candidate, "Output path")


def validate_job_id(job_id: str) -> str:
    """Validate the externally visible job ID format."""
    if not isinstance(job_id, str) or _JOB_ID_PATTERN.fullmatch(job_id) is None:
        raise PathPolicyError(
            "Invalid job_id: expected exactly 8 lowercase hex characters"
        )
    return job_id


def resolve_job_directory(jobs_root: PathValue, job_id: str) -> Path:
    """Validate a job ID and resolve its directory inside the jobs root."""
    validated_id = validate_job_id(job_id)
    root = Path(jobs_root).resolve()
    try:
        return _resolve_within(root, root / validated_id, "Job path")
    except PathPolicyError as exc:
        raise PathPolicyError(f"Invalid job_id: {exc}") from exc


def resolve_job_file(job_dir: PathValue, filename: str) -> Path:
    """Resolve a fixed job filename and confine it to the job directory."""
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
    ):
        raise PathPolicyError(f"Invalid job file name: {filename!r}")

    root = Path(job_dir).resolve()
    try:
        return _resolve_within(root, root / filename, "Job file path")
    except PathPolicyError as exc:
        raise PathPolicyError(f"Invalid job file path: {exc}") from exc
