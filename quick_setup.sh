#!/usr/bin/env bash
# Install the pinned RNAformer inference runtime at its final path.

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${RNAFORMER_ENV_DIR:-${ROOT_DIR}/env}"
REPO_DIR="${RNAFORMER_REPO_DIR:-${ROOT_DIR}/repo/RNAformer}"
BASE_PYTHON="${RNAFORMER_PYTHON:-python3}"
ENV_MANAGER="${RNAFORMER_ENV_MANAGER:-auto}"
UPSTREAM_URL="${RNAFORMER_UPSTREAM_URL:-https://github.com/automl/RNAformer.git}"
UPSTREAM_COMMIT="196e7dea01e5446cfbcb9e9b594cd10a8b537372"
REQUIREMENTS_FILE="${ROOT_DIR}/requirements.txt"
UPSTREAM_PATCH="${ROOT_DIR}/patches/rnaformer_fp16_mask_bias.patch"

REPO_STAGING=""
TRANSACTION_ACTIVE=0
BACKUP_DIR=""

rollback_environment() {
    set +e
    if [[ -e "${ENV_DIR}" || -L "${ENV_DIR}" ]]; then
        rm -rf -- "${ENV_DIR}"
    fi
    if [[ -n "${BACKUP_DIR}" && ( -e "${BACKUP_DIR}" || -L "${BACKUP_DIR}" ) ]]; then
        mv -- "${BACKUP_DIR}" "${ENV_DIR}"
    fi
    BACKUP_DIR=""
    TRANSACTION_ACTIVE=0
}

cleanup() {
    local status=$?
    trap - ERR EXIT
    if [[ "${TRANSACTION_ACTIVE}" -eq 1 ]]; then
        rollback_environment
    fi
    if [[ -n "${REPO_STAGING}" && -d "${REPO_STAGING}" ]]; then
        rm -rf -- "${REPO_STAGING}"
    fi
    exit "${status}"
}

on_error() {
    local status=$?
    trap - ERR
    if [[ "${TRANSACTION_ACTIVE}" -eq 1 ]]; then
        rollback_environment
    fi
    exit "${status}"
}

trap cleanup EXIT
trap on_error ERR

fail() {
    printf 'Error: %s\n' "$*" >&2
    return 1
}

absolute_path() {
    local path="$1"
    local parent
    parent="$(dirname -- "${path}")"
    mkdir -p -- "${parent}"
    parent="$(cd -- "${parent}" && pwd -P)"
    printf '%s/%s\n' "${parent}" "$(basename -- "${path}")"
}

require_command() {
    local command_name="$1"
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        fail "Required command not found: ${command_name}"
    fi
}

check_base_python() {
    require_command "${BASE_PYTHON}"
    if ! "${BASE_PYTHON}" -c \
        'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 12) else 1)'; then
        fail "Python 3.10-3.11 is required (configured interpreter: ${BASE_PYTHON})."
    fi
}

check_ensurepip() {
    if ! "${BASE_PYTHON}" -m ensurepip --version >/dev/null 2>&1; then
        printf '%s\n' \
            "Install python3-venv (for example: apt-get install python3-venv)," \
            "or install uv/virtualenv and rerun quick_setup.sh." >&2
        fail "ensurepip is unavailable, so '${BASE_PYTHON} -m venv' cannot install pip."
    fi
}

select_environment_manager() {
    local requested="$1"

    if [[ "${requested}" != "auto" ]]; then
        case "${requested}" in
            uv|mamba|conda|venv|virtualenv)
                printf '%s\n' "${requested}"
                ;;
            *)
                fail "Unknown RNAFORMER_ENV_MANAGER '${requested}'."
                ;;
        esac
        return 0
    fi

    if command -v uv >/dev/null 2>&1; then
        printf 'uv\n'
    elif command -v mamba >/dev/null 2>&1; then
        printf 'mamba\n'
    elif command -v conda >/dev/null 2>&1; then
        printf 'conda\n'
    elif command -v virtualenv >/dev/null 2>&1; then
        printf 'virtualenv\n'
    elif "${BASE_PYTHON}" -m ensurepip --version >/dev/null 2>&1; then
        printf 'venv\n'
    else
        printf '%s\n' \
            "The configured Python lacks ensurepip. Install python3-venv," \
            "or install uv/virtualenv and rerun quick_setup.sh." >&2
        fail "No usable environment manager found (uv, mamba, conda, virtualenv, or venv)."
    fi
}

is_conda_manager() {
    case "$1" in
        conda|mamba) return 0 ;;
        *) return 1 ;;
    esac
}

existing_environment_manager() {
    local requested="$1"

    if [[ -d "${ENV_DIR}/conda-meta" ]]; then
        if is_conda_manager "${requested}"; then
            printf '%s\n' "${requested}"
        elif [[ "${requested}" == "auto" ]]; then
            if command -v mamba >/dev/null 2>&1; then
                printf 'mamba\n'
            elif command -v conda >/dev/null 2>&1; then
                printf 'conda\n'
            else
                fail "The existing environment is a conda prefix, but neither conda nor mamba is available."
            fi
        else
            fail "Existing environment is a conda prefix but manager '${requested}' was requested."
        fi
    else
        printf '%s\n' "${requested}"
    fi
}

create_environment() {
    local manager="$1"
    local -a pip_check

    case "${manager}" in
        uv)
            require_command uv
            uv venv --python "${BASE_PYTHON}" --seed "${ENV_DIR}"
            ;;
        mamba)
            require_command mamba
            mamba create --yes --prefix "${ENV_DIR}" python=3.10 pip
            ;;
        conda)
            require_command conda
            conda create --yes --prefix "${ENV_DIR}" python=3.10 pip
            ;;
        venv)
            check_ensurepip
            "${BASE_PYTHON}" -m venv "${ENV_DIR}"
            ;;
        virtualenv)
            require_command virtualenv
            virtualenv --python "${BASE_PYTHON}" "${ENV_DIR}"
            ;;
        *)
            fail "Unsupported environment manager: ${manager}"
            ;;
    esac

    if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
        fail "The ${manager} environment did not create ${ENV_DIR}/bin/python."
    fi
    if is_conda_manager "${manager}"; then
        pip_check=("${manager}" run -p "${ENV_DIR}" python -m pip --version)
    else
        pip_check=("${ENV_DIR}/bin/python" -m pip --version)
    fi
    if ! "${pip_check[@]}" >/dev/null 2>&1; then
        fail "The ${manager} environment does not contain a working pip."
    fi
}

install_requirements() {
    local manager="$1"

    if is_conda_manager "${manager}"; then
        "${manager}" run -p "${ENV_DIR}" python -m pip install \
            --disable-pip-version-check --requirement "${REQUIREMENTS_FILE}"
    else
        "${ENV_DIR}/bin/python" -m pip install --disable-pip-version-check \
            --requirement "${REQUIREMENTS_FILE}"
    fi
}

smoke_environment() {
    local manager="$1"

    (
        set -euo pipefail
        if is_conda_manager "${manager}"; then
            require_command "${manager}" || exit 1
            run() {
                "${manager}" run -p "${ENV_DIR}" "$@"
            }
        else
            # shellcheck disable=SC1091
            source "${ENV_DIR}/bin/activate" || exit 1
            run() {
                "$@"
            }
            command -v python >/dev/null || exit 1
        fi
        run python --version || exit 1
        run pip --version || exit 1
        run fastmcp --help >/dev/null || exit 1
        run python -m pip check || exit 1
        run env \
            "PYTHONPATH=${REPO_DIR}:${ROOT_DIR}/src:${ROOT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
            python -c '
import sys

import fastmcp
import mcp
import pydantic
import loguru
import setuptools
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
import server

assert (3, 10) <= sys.version_info[:2] < (3, 12)
assert RiboFormer is not None
assert server.mcp is not None
' || exit 1
    )
}

print_activation_hint() {
    local manager="$1"

    if is_conda_manager "${manager}"; then
        printf 'Activate with: conda activate %s\n' "${ENV_DIR}"
    else
        printf 'Activate with: source %s/bin/activate\n' "${ENV_DIR}"
    fi
}

make_backup_path() {
    local backup
    backup="${ENV_DIR}.backup.$(date -u '+%Y%m%dT%H%M%S%NZ').$$"
    if [[ -e "${backup}" || -L "${backup}" ]]; then
        fail "Backup path already exists: ${backup}"
    fi
    printf '%s\n' "${backup}"
}

ensure_upstream() {
    local current_commit=""
    local checkout=""

    if [[ -d "${REPO_DIR}/.git" ]]; then
        current_commit="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
        if [[ "${current_commit}" == "${UPSTREAM_COMMIT}" ]]; then
            printf 'Using pinned RNAformer checkout at %s\n' "${REPO_DIR}"
            return 0
        fi
        printf '%s\n' "Move '${REPO_DIR}' aside and rerun quick_setup.sh." >&2
        fail "Existing RNAformer checkout is at '${current_commit:-unknown}', expected ${UPSTREAM_COMMIT}."
    fi

    if [[ -e "${REPO_DIR}" ]]; then
        printf '%s\n' "Move it aside and rerun quick_setup.sh." >&2
        fail "Existing path is not a pinned RNAformer checkout: ${REPO_DIR}"
    fi

    require_command git
    REPO_STAGING="$(mktemp -d "$(dirname -- "${REPO_DIR}")/.RNAformer.tmp.XXXXXX")"
    checkout="${REPO_STAGING}/checkout"
    printf 'Cloning RNAformer at %s\n' "${UPSTREAM_COMMIT}"
    git clone --no-checkout "${UPSTREAM_URL}" "${checkout}"
    git -C "${checkout}" checkout --detach "${UPSTREAM_COMMIT}"

    current_commit="$(git -C "${checkout}" rev-parse HEAD)"
    if [[ "${current_commit}" != "${UPSTREAM_COMMIT}" ]]; then
        fail "Cloned RNAformer at '${current_commit}', expected ${UPSTREAM_COMMIT}."
    fi

    mv -- "${checkout}" "${REPO_DIR}"
    rm -rf -- "${REPO_STAGING}"
    REPO_STAGING=""
}

ensure_upstream_patch() {
    [[ -f "${UPSTREAM_PATCH}" ]] ||
        fail "Missing upstream compatibility patch: ${UPSTREAM_PATCH}."

    if git -C "${REPO_DIR}" apply --reverse --check "${UPSTREAM_PATCH}" >/dev/null 2>&1; then
        printf 'RNAformer fp16 compatibility patch already applied\n'
        return 0
    fi
    if ! git -C "${REPO_DIR}" apply --check "${UPSTREAM_PATCH}"; then
        fail "RNAformer fp16 compatibility patch does not apply to ${REPO_DIR}."
    fi
    git -C "${REPO_DIR}" apply "${UPSTREAM_PATCH}"
    printf 'Applied RNAformer fp16 compatibility patch\n'
}

main() {
    [[ -f "${REQUIREMENTS_FILE}" ]] ||
        fail "Missing ${REQUIREMENTS_FILE}."

    ENV_DIR="$(absolute_path "${ENV_DIR}")"
    REPO_DIR="$(absolute_path "${REPO_DIR}")"

    printf 'Setting up RNAformer MCP inference environment\n'
    ensure_upstream
    ensure_upstream_patch

    local manager=""
    manager="$(existing_environment_manager "${ENV_MANAGER}")"
    if [[ -e "${ENV_DIR}" || -L "${ENV_DIR}" ]]; then
        if smoke_environment "${manager}"; then
            printf 'Reusing validated existing environment at %s\n' "${ENV_DIR}"
            print_activation_hint "${manager}"
            return 0
        fi
        printf 'Existing environment failed validation; replacing it transactionally.\n'
        BACKUP_DIR="$(make_backup_path)"
        mv -- "${ENV_DIR}" "${BACKUP_DIR}"
        TRANSACTION_ACTIVE=1
    else
        TRANSACTION_ACTIVE=1
    fi

    check_base_python
    if [[ -z "${manager}" || "${manager}" == "auto" ]]; then
        manager="$(select_environment_manager "${ENV_MANAGER}")"
    fi
    printf 'Creating environment with %s at %s\n' "${manager}" "${ENV_DIR}"
    create_environment "${manager}"
    install_requirements "${manager}"
    smoke_environment "${manager}"

    TRANSACTION_ACTIVE=0
    if [[ -n "${BACKUP_DIR}" ]]; then
        printf 'Previous environment backup: %s\n' "${BACKUP_DIR}"
    fi
    printf 'Setup complete: %s/bin/python\n' "${ENV_DIR}"
    print_activation_hint "${manager}"
}

main "$@"
