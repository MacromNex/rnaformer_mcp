#!/usr/bin/env bash
# Install the pinned RNAformer inference runtime in an isolated environment.

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${RNAFORMER_ENV_DIR:-${ROOT_DIR}/env}"
REPO_DIR="${RNAFORMER_REPO_DIR:-${ROOT_DIR}/repo/RNAformer}"
BASE_PYTHON="${RNAFORMER_PYTHON:-python3}"
ENV_MANAGER="${RNAFORMER_ENV_MANAGER:-auto}"
UPSTREAM_URL="${RNAFORMER_UPSTREAM_URL:-https://github.com/automl/RNAformer.git}"
UPSTREAM_COMMIT="196e7dea01e5446cfbcb9e9b594cd10a8b537372"
REQUIREMENTS_FILE="${ROOT_DIR}/requirements.txt"

STAGING_PARENT=""
STAGED_ENV=""
REPO_STAGING=""

cleanup() {
    if [[ -n "${STAGING_PARENT}" && -d "${STAGING_PARENT}" ]]; then
        rm -rf -- "${STAGING_PARENT}"
    fi
    if [[ -n "${REPO_STAGING}" && -d "${REPO_STAGING}" ]]; then
        rm -rf -- "${REPO_STAGING}"
    fi
}
trap cleanup EXIT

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
        return 1
    fi
}

check_base_python() {
    require_command "${BASE_PYTHON}"
    if ! "${BASE_PYTHON}" -c \
        'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
        fail "Python 3.10 or newer is required (configured interpreter: ${BASE_PYTHON})."
        return 1
    fi
}

check_ensurepip() {
    if ! "${BASE_PYTHON}" -m ensurepip --version >/dev/null 2>&1; then
        printf '%s\n' \
            "Install python3-venv (for example: apt-get install python3-venv)," \
            "or install uv/virtualenv and rerun quick_setup.sh." >&2
        fail "ensurepip is unavailable, so '${BASE_PYTHON} -m venv' cannot install pip."
        return 1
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
                return 1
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
        return 1
    fi
}

environment_is_ready() {
    [[ -x "${ENV_DIR}/bin/python" ]] &&
        "${ENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1
}

create_staged_environment() {
    local manager="$1"
    local env_parent env_name
    env_parent="$(dirname -- "${ENV_DIR}")"
    env_name="$(basename -- "${ENV_DIR}")"

    STAGING_PARENT="$(mktemp -d "${env_parent}/.${env_name}.tmp.XXXXXX")"
    STAGED_ENV="${STAGING_PARENT}/${env_name}"

    case "${manager}" in
        uv)
            require_command uv
            uv venv --python "${BASE_PYTHON}" --seed "${STAGED_ENV}"
            ;;
        mamba)
            require_command mamba
            mamba create --yes --prefix "${STAGED_ENV}" python=3.10 pip
            ;;
        conda)
            require_command conda
            conda create --yes --prefix "${STAGED_ENV}" python=3.10 pip
            ;;
        venv)
            check_ensurepip
            "${BASE_PYTHON}" -m venv "${STAGED_ENV}"
            ;;
        virtualenv)
            require_command virtualenv
            virtualenv --python "${BASE_PYTHON}" "${STAGED_ENV}"
            ;;
        *)
            fail "Unsupported environment manager: ${manager}"
            return 1
            ;;
    esac

    if [[ ! -x "${STAGED_ENV}/bin/python" ]]; then
        fail "The ${manager} environment did not create ${STAGED_ENV}/bin/python."
        return 1
    fi
    if ! "${STAGED_ENV}/bin/python" -m pip --version >/dev/null 2>&1; then
        fail "The ${manager} environment does not contain a working pip."
        return 1
    fi
}

publish_staged_environment() {
    local backup=""

    if [[ -e "${ENV_DIR}" || -L "${ENV_DIR}" ]]; then
        backup="${ENV_DIR}.old.$$"
        mv -- "${ENV_DIR}" "${backup}"
    fi

    if ! mv -- "${STAGED_ENV}" "${ENV_DIR}"; then
        if [[ -n "${backup}" && -e "${backup}" ]]; then
            mv -- "${backup}" "${ENV_DIR}"
        fi
        fail "Could not publish the completed environment at ${ENV_DIR}."
        return 1
    fi

    if [[ -n "${backup}" ]]; then
        rm -rf -- "${backup}"
    fi
    rm -rf -- "${STAGING_PARENT}"
    STAGING_PARENT=""
    STAGED_ENV=""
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
        return 1
    fi

    if [[ -e "${REPO_DIR}" ]]; then
        printf '%s\n' "Move it aside and rerun quick_setup.sh." >&2
        fail "Existing path is not a pinned RNAformer checkout: ${REPO_DIR}"
        return 1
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
        return 1
    fi

    mv -- "${checkout}" "${REPO_DIR}"
    rm -rf -- "${REPO_STAGING}"
    REPO_STAGING=""
}

install_requirements() {
    local env_python="$1"

    if "${env_python}" -c \
        'import importlib.util; raise SystemExit(0 if importlib.util.find_spec("deepspeed") else 1)' \
        >/dev/null 2>&1; then
        printf 'Removing unsupported training dependency: deepspeed\n'
        "${env_python}" -m pip uninstall --yes deepspeed
    fi

    "${env_python}" -m pip install --disable-pip-version-check \
        --requirement "${REQUIREMENTS_FILE}"
}

smoke_test() {
    local env_python="$1"

    "${env_python}" -m pip check
    PYTHONPATH="${REPO_DIR}:${ROOT_DIR}/src:${ROOT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
        "${env_python}" -c '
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
import server

assert RiboFormer is not None
assert server.mcp is not None
'
}

main() {
    [[ -f "${REQUIREMENTS_FILE}" ]] ||
        fail "Missing ${REQUIREMENTS_FILE}."

    ENV_DIR="$(absolute_path "${ENV_DIR}")"
    REPO_DIR="$(absolute_path "${REPO_DIR}")"

    printf 'Setting up RNAformer MCP inference environment\n'
    ensure_upstream

    local env_python="${ENV_DIR}/bin/python"
    if environment_is_ready; then
        printf 'Reusing existing environment at %s\n' "${ENV_DIR}"
    else
        check_base_python
        local manager
        manager="$(select_environment_manager "${ENV_MANAGER}")"
        printf 'Creating environment with %s at %s\n' "${manager}" "${ENV_DIR}"
        create_staged_environment "${manager}"
        env_python="${STAGED_ENV}/bin/python"
    fi

    install_requirements "${env_python}"
    smoke_test "${env_python}"

    if [[ -n "${STAGED_ENV}" ]]; then
        publish_staged_environment
        env_python="${ENV_DIR}/bin/python"
    fi

    printf 'Setup complete: %s\n' "${env_python}"
    printf 'Activate with: source %s/bin/activate\n' "${ENV_DIR}"
}

main "$@"
