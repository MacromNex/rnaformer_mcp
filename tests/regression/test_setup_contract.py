"""Regression contract for the inference installation workflow."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "requirements.txt"
DEV_REQUIREMENTS = ROOT / "requirements-dev.txt"
SETUP = ROOT / "quick_setup.sh"
UPSTREAM_COMMIT = "196e7dea01e5446cfbcb9e9b594cd10a8b537372"

REQUIRED_PACKAGES = {
    "fastmcp",
    "mcp",
    "pydantic",
    "loguru",
    "torch",
    "numpy",
    "pyyaml",
    "einops",
    "loralib",
    "rotary-embedding-torch",
    "pandas",
    "tabulate",
    "tqdm",
}


def requirement_names(path: Path) -> set[str]:
    """Return normalized project names from a simple requirements file."""
    names = set()
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = line
        for separator in ("[", "=", "<", ">", "!", "~", " "):
            name = name.split(separator, 1)[0]
        names.add(name.lower().replace("_", "-"))
    return names


def run_setup(
    tmp_path: Path,
    *,
    base_python: Path,
    env_manager: str,
    env_dir: Path | None = None,
    extra_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    target = env_dir or (tmp_path / "env")
    environment = os.environ.copy()
    environment.update(
        {
            "RNAFORMER_ENV_DIR": str(target),
            "RNAFORMER_ENV_MANAGER": env_manager,
            "RNAFORMER_PYTHON": str(base_python),
            "RNAFORMER_REPO_DIR": str(ROOT / "repo" / "RNAformer"),
        }
    )
    if extra_path is not None:
        environment["PATH"] = f"{extra_path}:{environment['PATH']}"
    return subprocess.run(
        ["bash", str(SETUP)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def write_executable(path: Path, source: str) -> None:
    path.write_text(textwrap.dedent(source))
    path.chmod(0o755)


def test_inference_requirements_exclude_training_only_deepspeed() -> None:
    assert REQUIREMENTS.is_file()
    names = requirement_names(REQUIREMENTS)

    assert REQUIRED_PACKAGES <= names
    assert "deepspeed" not in names
    assert "deepspeed" not in REQUIREMENTS.read_text().lower()


def test_dev_requirements_extend_runtime_requirements_with_pytest() -> None:
    assert DEV_REQUIREMENTS.is_file()
    lines = {
        line.strip()
        for line in DEV_REQUIREMENTS.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    names = requirement_names(DEV_REQUIREMENTS)

    assert "-r requirements.txt" in lines
    assert "pytest" in names


def test_quick_setup_has_valid_shell_syntax_and_install_contract() -> None:
    syntax = subprocess.run(
        ["bash", "-n", str(SETUP)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    script = SETUP.read_text()
    assert UPSTREAM_COMMIT in script
    for manager in ("uv", "mamba", "conda", "venv", "virtualenv"):
        assert manager in script
    for behavior in ("mktemp", "trap ", "ensurepip", "pip check", "server"):
        assert behavior in script


def test_venv_without_ensurepip_fails_without_publishing_partial_env(
    tmp_path: Path,
) -> None:
    fake_python = tmp_path / "python3"
    write_executable(
        fake_python,
        """
        #!/usr/bin/env bash
        set -eu
        if [[ "${1:-}" == "-c" ]]; then
            exit 0
        fi
        if [[ "${1:-}" == "-m" && "${2:-}" == "ensurepip" ]]; then
            echo "No module named ensurepip" >&2
            exit 1
        fi
        exit 0
        """,
    )
    target = tmp_path / "env"

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    output = f"{result.stdout}\n{result.stderr}".lower()
    assert result.returncode != 0
    assert "ensurepip" in output
    assert "python3-venv" in output
    assert not target.exists()
    assert list(tmp_path.glob(".env.tmp.*")) == []


def test_failed_staged_creation_keeps_existing_target_and_cleans_temp(
    tmp_path: Path,
) -> None:
    fake_python = tmp_path / "python3"
    write_executable(
        fake_python,
        """
        #!/usr/bin/env bash
        set -eu
        if [[ "${1:-}" == "-c" ]]; then
            exit 0
        fi
        if [[ "${1:-}" == "-m" && "${2:-}" == "ensurepip" ]]; then
            exit 0
        fi
        if [[ "${1:-}" == "-m" && "${2:-}" == "venv" ]]; then
            staged="${@: -1}"
            mkdir -p "$staged/bin"
            cat > "$staged/bin/python" <<'EOF'
        #!/usr/bin/env bash
        exit 1
        EOF
            chmod +x "$staged/bin/python"
            exit 0
        fi
        exit 0
        """,
    )
    target = tmp_path / "env"
    target.mkdir()
    sentinel = target / "keep-me"
    sentinel.write_text("previous environment\n")

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode != 0
    assert sentinel.read_text() == "previous environment\n"
    assert list(tmp_path.glob(".env.tmp.*")) == []


def test_ready_environment_is_reused_without_invoking_a_manager(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    (target / "bin").mkdir(parents=True)
    env_python = target / "bin" / "python"
    write_executable(env_python, "#!/usr/bin/env bash\nexit 0\n")

    base_python = tmp_path / "python3"
    write_executable(base_python, "#!/usr/bin/env bash\nexit 0\n")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    manager_marker = tmp_path / "uv-called"
    write_executable(
        fake_bin / "uv",
        f"""
        #!/usr/bin/env bash
        touch "{manager_marker}"
        exit 1
        """,
    )

    for _ in range(2):
        result = run_setup(
            tmp_path,
            base_python=base_python,
            env_manager="uv",
            env_dir=target,
            extra_path=fake_bin,
        )
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"

    assert not manager_marker.exists()
    assert env_python.is_file()
    assert list(tmp_path.glob(".env.tmp.*")) == []


def test_runtime_dependency_import_smoke() -> None:
    code = textwrap.dedent(
        """
        import fastmcp
        import mcp
        import pydantic
        import loguru
        import torch
        import numpy
        import yaml
        import einops
        import loralib
        import rotary_embedding_torch
        import pandas
        import tabulate
        import tqdm

        from RNAformer.model.RNAformer import RiboFormer
        """
    )
    environment = os.environ.copy()
    python_path = [
        str(ROOT / "repo" / "RNAformer"),
        str(ROOT / "src"),
        str(ROOT / "scripts"),
    ]
    environment["PYTHONPATH"] = os.pathsep.join(
        [*python_path, environment.get("PYTHONPATH", "")]
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
