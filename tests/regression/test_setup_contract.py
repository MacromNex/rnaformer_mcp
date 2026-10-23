"""Regression contract for the inference installation workflow."""

from __future__ import annotations

import os
import shlex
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
    "setuptools",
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
    path.write_text(textwrap.dedent(source).lstrip("\n"))
    path.chmod(0o755)


def write_fake_environment(
    path: Path,
    *,
    fastmcp_ok: bool = True,
    pip_install_ok: bool = True,
    pip_install_log: Path | None = None,
    create_activate: bool = True,
) -> None:
    bin_dir = path / "bin"
    bin_dir.mkdir(parents=True)
    install_log_command = (
        f'touch "{pip_install_log}"'
        if pip_install_log is not None
        else "true"
    )
    write_executable(
        bin_dir / "python",
        f"""
        #!/usr/bin/env bash
        set -eu
        if [[ "${{1:-}}" == "--version" ]]; then
            echo "Python 3.10.12"
            exit 0
        fi
        if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
            if [[ "${{3:-}}" == "install" ]]; then
                {install_log_command}
                if [[ "{str(pip_install_ok).lower()}" != "true" ]]; then
                    exit 1
                fi
            fi
            if [[ "${{3:-}}" == "--version" ]]; then
                echo "pip 22.0.2"
            fi
            exit 0
        fi
        exit 0
        """,
    )
    write_executable(
        bin_dir / "pip",
        """
        #!/usr/bin/env bash
        set -eu
        echo "pip 22.0.2"
        """,
    )
    write_executable(
        bin_dir / "fastmcp",
        f"""
        #!/usr/bin/env bash
        set -eu
        if [[ "{str(fastmcp_ok).lower()}" != "true" ]]; then
            echo "fastmcp console script failed" >&2
            exit 1
        fi
        echo "Usage: fastmcp"
        """,
    )
    if create_activate:
        (bin_dir / "activate").write_text(
            textwrap.dedent(
                """
                _RNAFORMER_TEST_ENV="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
                export VIRTUAL_ENV="${_RNAFORMER_TEST_ENV}"
                export PATH="${_RNAFORMER_TEST_ENV}/bin:${PATH}"
                hash -r
                unset _RNAFORMER_TEST_ENV
                """
            )
        )


def write_fake_venv_python(path: Path, template: Path, invocation_log: Path) -> None:
    write_executable(
        path,
        f"""
        #!/usr/bin/env bash
        set -eu
        if [[ "${{1:-}}" == "-c" ]]; then
            exit 0
        fi
        if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "ensurepip" ]]; then
            exit 0
        fi
        if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "venv" ]]; then
            target="${{@: -1}}"
            printf '%s\\n' "$target" > "{invocation_log}"
            cp -a "{template}" "$target"
            exit 0
        fi
        exit 0
        """,
    )


def write_fake_manager_environment(
    path: Path,
    *,
    manager_name: str,
    template: Path,
    invocation_log: Path,
) -> None:
    write_executable(
        path / manager_name,
        f"""
        #!{sys.executable}
        import os
        import shutil
        import sys
        from pathlib import Path

        with Path({str(invocation_log)!r}).open("a") as log:
            log.write(" ".join(sys.argv[1:]) + "\\n")

        command = sys.argv[1]
        if command == "create":
            prefix = Path(sys.argv[sys.argv.index("--prefix") + 1])
            (prefix / "bin").mkdir(parents=True)
            (prefix / "conda-meta").mkdir()
            for source in Path({str(template)!r}).joinpath("bin").iterdir():
                destination = prefix / "bin" / source.name
                shutil.copy2(source, destination)
                destination.chmod(0o755)
            raise SystemExit(0)

        if command == "run":
            arguments = sys.argv[2:]
            if arguments[0] not in {"-p", "--prefix"}:
                raise SystemExit("missing run prefix")
            prefix = Path(arguments[1])
            arguments = arguments[2:]
            environment = os.environ.copy()
            environment["PATH"] = (
                str(prefix / "bin") + os.pathsep + environment["PATH"]
            )
            os.execvpe(arguments[0], arguments, environment)

        raise SystemExit(f"unexpected {manager_name} command: {{command}}")
        """,
    )


def test_inference_requirements_exclude_training_only_deepspeed() -> None:
    assert REQUIREMENTS.is_file()
    names = requirement_names(REQUIREMENTS)

    assert REQUIRED_PACKAGES <= names
    assert "deepspeed" not in names
    assert "deepspeed" not in REQUIREMENTS.read_text().lower()


def test_setup_supports_only_the_pinned_python_minor_versions() -> None:
    script = SETUP.read_text()
    readme = (ROOT / "README.md").read_text()

    assert "(3, 12)" in script
    assert "3.10-3.11" in readme


def test_unsupported_python_fails_before_creating_environment(
    tmp_path: Path,
) -> None:
    fake_python = tmp_path / "python3"
    write_executable(fake_python, "#!/usr/bin/env bash\nexit 1\n")
    target = tmp_path / "env"

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode != 0
    assert "Python 3.10-3.11" in result.stderr
    assert not target.exists()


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
    for behavior in (
        "mktemp",
        "trap ",
        "ensurepip",
        "pip check",
        'source "${ENV_DIR}/bin/activate"',
        "fastmcp --help",
        "rollback_environment",
        "Previous environment backup:",
        "server",
    ):
        assert behavior in script
    assert "STAGED_ENV" not in script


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


def test_fresh_environment_is_created_at_final_path_and_activates(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    template = tmp_path / "template"
    invocation_log = tmp_path / "venv-target"
    write_fake_environment(template)
    fake_python = tmp_path / "python3"
    write_fake_venv_python(fake_python, template, invocation_log)

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert invocation_log.read_text().strip() == str(target)
    assert (target / "bin" / "activate").is_file()
    activated = subprocess.run(
        [
            "bash",
            "-c",
            (
                f"source {shlex.quote(str(target / 'bin' / 'activate'))}; "
                f"test \"$(command -v python)\" = "
                f"{shlex.quote(str(target / 'bin' / 'python'))}; "
                "python --version; pip --version; fastmcp --help"
            ),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert activated.returncode == 0, activated.stderr
    assert "pip 22.0.2" in activated.stdout
    assert list(tmp_path.glob("env.backup.*")) == []
    assert list(tmp_path.glob(".env.tmp.*")) == []


def test_invalid_existing_environment_is_replaced_with_documented_backup(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    write_fake_environment(target, fastmcp_ok=False)
    sentinel = target / "keep-me"
    sentinel.write_text("previous environment\n")

    template = tmp_path / "template"
    invocation_log = tmp_path / "venv-target"
    write_fake_environment(template)
    fake_python = tmp_path / "python3"
    write_fake_venv_python(fake_python, template, invocation_log)

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert invocation_log.read_text().strip() == str(target)
    backups = list(tmp_path.glob("env.backup.*"))
    assert len(backups) == 1
    assert (backups[0] / "keep-me").read_text() == "previous environment\n"
    assert f"Previous environment backup: {backups[0]}" in result.stdout

    activated = subprocess.run(
        [
            "bash",
            "-c",
            (
                f"source {shlex.quote(str(target / 'bin' / 'activate'))}; "
                "fastmcp --help >/dev/null"
            ),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert activated.returncode == 0, activated.stderr


def test_failed_replacement_restores_existing_environment(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    write_fake_environment(target, fastmcp_ok=False)
    sentinel = target / "keep-me"
    sentinel.write_text("previous environment\n")

    template = tmp_path / "template"
    invocation_log = tmp_path / "venv-target"
    write_fake_environment(template, fastmcp_ok=False)
    fake_python = tmp_path / "python3"
    write_fake_venv_python(fake_python, template, invocation_log)

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode != 0
    assert sentinel.read_text() == "previous environment\n"
    assert list(tmp_path.glob("env.backup.*")) == []
    assert (target / "bin" / "fastmcp").is_file()


def test_failed_replacement_install_restores_existing_environment(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    write_fake_environment(target, fastmcp_ok=False)
    sentinel = target / "keep-me"
    sentinel.write_text("previous environment\n")

    template = tmp_path / "template"
    invocation_log = tmp_path / "venv-target"
    write_fake_environment(template, pip_install_ok=False)
    fake_python = tmp_path / "python3"
    write_fake_venv_python(fake_python, template, invocation_log)

    result = run_setup(
        tmp_path,
        base_python=fake_python,
        env_manager="venv",
        env_dir=target,
    )

    assert result.returncode != 0
    assert sentinel.read_text() == "previous environment\n"
    assert list(tmp_path.glob("env.backup.*")) == []


def test_ready_environment_is_reused_without_mutation(
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    pip_install_log = tmp_path / "pip-install-called"
    write_fake_environment(target, pip_install_log=pip_install_log)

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

    result = run_setup(
        tmp_path,
        base_python=base_python,
        env_manager="uv",
        env_dir=target,
        extra_path=fake_bin,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "Reusing validated existing environment" in result.stdout
    assert not manager_marker.exists()
    assert not pip_install_log.exists()
    assert (target / "bin" / "python").is_file()
    assert list(tmp_path.glob(".env.tmp.*")) == []


@pytest.mark.parametrize("manager_name", ["conda", "mamba"])
def test_conda_prefixes_use_manager_run_without_bin_activate(
    manager_name: str,
    tmp_path: Path,
) -> None:
    target = tmp_path / "env"
    template = tmp_path / "conda-template"
    write_fake_environment(template, create_activate=False)
    invocation_log = tmp_path / "manager-invocations.log"
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    write_fake_manager_environment(
        fake_bin,
        manager_name=manager_name,
        template=template,
        invocation_log=invocation_log,
    )
    base_python = tmp_path / "python3"
    write_executable(base_python, "#!/usr/bin/env bash\nexit 0\n")

    fresh = run_setup(
        tmp_path,
        base_python=base_python,
        env_manager=manager_name,
        env_dir=target,
        extra_path=fake_bin,
    )

    assert fresh.returncode == 0, f"{fresh.stdout}\n{fresh.stderr}"
    assert (target / "conda-meta").is_dir()
    assert (target / "bin" / "python").is_file()
    assert (target / "bin" / "activate").exists() is False
    assert "conda activate" in fresh.stdout
    calls = invocation_log.read_text().splitlines()
    assert any(call.startswith("create ") for call in calls)
    assert sum(call.startswith("run -p ") for call in calls) >= 2
    assert all("bin/activate" not in call for call in calls)

    reused = run_setup(
        tmp_path,
        base_python=base_python,
        env_manager=manager_name,
        env_dir=target,
        extra_path=fake_bin,
    )

    assert reused.returncode == 0, f"{reused.stdout}\n{reused.stderr}"
    assert "Reusing validated existing environment" in reused.stdout
    reused_calls = invocation_log.read_text().splitlines()
    assert sum(call.startswith("run -p ") for call in reused_calls) >= 4
    assert sum(call.startswith("create ") for call in reused_calls) == 1


def test_real_activated_environment_exposes_python_pip_and_fastmcp() -> None:
    activate = Path(sys.prefix) / "bin" / "activate"
    assert activate.is_file(), f"expected a real activated test environment: {activate}"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "scripts")]
    )
    command = (
        f"source {shlex.quote(str(activate))}; "
        "python --version; "
        "pip --version; "
        "fastmcp --help >/dev/null; "
        "python -c 'import server; assert server.mcp is not None'"
    )

    result = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Python 3.1" in result.stdout
    assert "pip" in result.stdout.lower()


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
