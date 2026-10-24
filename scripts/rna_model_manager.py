#!/usr/bin/env python3
"""
Script: rna_model_manager.py
Description: Download and manage RNAformer models and datasets

Original Use Case: examples/use_case_3_download_models.py
Dependencies Removed: All functions inlined, no repo dependencies

Usage:
    python scripts/rna_model_manager.py --action <action> [--model <model_name>] [--dataset test_sets] [--output <output_file>]

Example:
    python scripts/rna_model_manager.py --action list_models --output models_info.json
    python scripts/rna_model_manager.py --action download --model intra_family
    python scripts/rna_model_manager.py --action download --dataset test_sets
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Union, Optional, Dict, Any, List
import json
import os
import sys
import urllib.request
import hashlib
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from path_policy import resolve_output_path

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "base_dir": "examples",
    "models_dir": "examples/models",
    "data_dir": "examples/data",
    "base_url": "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer",
    "timeout": 30,
    "verify_integrity": True,
    "retry_attempts": 3,
    "retry_delay": 0.5,
}
NESTED_CONFIG_SECTIONS = {
    "directories",
    "download",
    "models",
    "datasets",
    "samples",
    "output",
}

# Authoritative official artifacts. Sizes and hashes are pinned so cached files
# are never trusted based on existence alone.
MODELS_INFO = {
    "biophysical": {
        "description": "RNAformer 32M trained on biophysical model data",
        "state_dict_file": "RNAformer_32M_state_dict_biophysical.pth",
        "config_file": "RNAformer_32M_config_biophysical.yml",
        "url_state": "models/RNAformer_32M_state_dict_biophysical.pth",
        "url_config": "models/RNAformer_32M_config_biophysical.yml",
        "state_size_bytes": 63204337,
        "config_size_bytes": 491,
        "state_sha256": "bd3c90c97893bc47597305f20400adf87a4a352907598d12556000a9a6b6cc8f",
        "config_sha256": "c4cb93a4fbe29edf737beb35cd92fc8373fe731624b59105bb94714c03b7203f",
    },
    "bprna": {
        "description": "RNAformer 32M trained on BPRNA dataset",
        "state_dict_file": "RNAformer_32M_state_dict_bprna.pth",
        "config_file": "RNAformer_32M_config_bprna.yml",
        "url_state": "models/RNAformer_32M_state_dict_bprna.pth",
        "url_config": "models/RNAformer_32M_config_bprna.yml",
        "state_size_bytes": 63501297,
        "config_size_bytes": 491,
        "state_sha256": "b2775613e9addafe30d17f7152dc985e8381826842d5d5056030006adfad6769",
        "config_sha256": "2af84e2caed3a784c5e45101be0a04c37c94f4605d3d3e3ed82a18c4d2948054",
    },
    "intra_family": {
        "description": "RNAformer 32M fine-tuned on intra-family data",
        "state_dict_file": "RNAformer_32M_state_dict_intra_family_finetuned.pth",
        "config_file": "RNAformer_32M_config_intra_family_finetuned.yml",
        "url_state": "models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
        "url_config": "models/RNAformer_32M_config_intra_family_finetuned.yml",
        "state_size_bytes": 73483284,
        "config_size_bytes": 731,
        "state_sha256": "d357c43e991cb44617e2f2733cbb090abfcaf56f63ef7b2142013232e07bf9c3",
        "config_sha256": "7f2e2a76aec247f3e467a54c173e02d1758f1b9ac14875f492219b5106e751d8",
    },
    "inter_family": {
        "description": "RNAformer 32M fine-tuned on inter-family data",
        "state_dict_file": "RNAformer_32M_state_dict_inter_family_finetuned.pth",
        "config_file": "RNAformer_32M_config_inter_family_finetuned.yml",
        "url_state": "models/RNAformer_32M_state_dict_inter_family_finetuned.pth",
        "url_config": "models/RNAformer_32M_config_inter_family_finetuned.yml",
        "state_size_bytes": 73483284,
        "config_size_bytes": 731,
        "state_sha256": "bd99f8d72084af52a368a527e6394626a98e6dd132e8f7b37d6bd1b258c34a0b",
        "config_sha256": "7f2e2a76aec247f3e467a54c173e02d1758f1b9ac14875f492219b5106e751d8",
    }
}

DATASETS_INFO = {
    "test_sets": {
        "description": "Official consolidated RNAformer evaluation test sets",
        "files": ["test_sets.plk"],
        "url": "datasets/test_sets.plk",
        "size_bytes": 4228411,
        "sha256": "12000d35e6a0501838587a8eabb47e75572f56da8460b3ee98c51836e8aa9181",
        # These names select subsets inside test_sets.plk; they are not downloads.
        "evaluation_selectors": {
            "synthetic_test": 3344,
            "pdb_ts1": 67,
            "pdb_ts2": 39,
            "pdb_ts3": 19,
            "pdb_ts_hard": 28,
            "bprna_ts0": 1305,
        },
    },
}

# ==============================================================================
# Inlined Utility Functions (simplified from original)
# ==============================================================================
def normalize_manager_config(
    config: Optional[Dict[str, Any]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Normalize documented nested config sections to flat runtime keys."""
    normalized = dict(DEFAULT_CONFIG)
    provided = dict(config or {})

    directories = provided.get("directories")
    if isinstance(directories, dict):
        for source_key, runtime_key in {
            "base_dir": "base_dir",
            "models_dir": "models_dir",
            "data_dir": "data_dir",
        }.items():
            if source_key in directories:
                normalized[runtime_key] = directories[source_key]

    download = provided.get("download")
    if isinstance(download, dict):
        for source_key, runtime_key in {
            "base_url": "base_url",
            "timeout": "timeout",
            "verify_integrity": "verify_integrity",
            "retry_attempts": "retry_attempts",
            "retry_delay": "retry_delay",
        }.items():
            if source_key in download:
                normalized[runtime_key] = download[source_key]

    for key, value in provided.items():
        if key in NESTED_CONFIG_SECTIONS or key.startswith("_"):
            continue
        normalized[key] = value
    normalized.update(overrides)
    return normalized


class DownloadProgressBar:
    """Simple progress bar for downloads (inlined from tqdm usage)."""

    def __init__(self, description="Downloading"):
        self.description = description
        self.last_percent = 0

    def update(self, downloaded: int, total: Optional[int]) -> None:
        if total:
            percent = min(100, (downloaded * 100) // total)
            if percent != self.last_percent:
                print(f"\r{self.description}: {percent}%", end='', flush=True)
                self.last_percent = percent


def calculate_sha256(filepath: Union[str, Path]) -> str:
    """Return the SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_file(
    filepath: Union[str, Path],
    expected_size: Optional[int],
    expected_sha256: Optional[str],
) -> tuple[bool, int, Optional[str]]:
    """Validate an artifact against exact size and SHA-256 metadata."""
    filepath = Path(filepath)
    if not filepath.is_file():
        return False, 0, None

    actual_size = filepath.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        return False, actual_size, None

    actual_sha256 = calculate_sha256(filepath)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        return False, actual_size, actual_sha256

    return True, actual_size, actual_sha256


def _archive_corrupt_file(filepath: Path) -> Path:
    """Move an invalid cache entry aside without overwriting earlier archives."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = filepath.with_name(f"{filepath.name}.corrupt-{timestamp}")
    suffix = 1
    while archive.exists():
        archive = filepath.with_name(
            f"{filepath.name}.corrupt-{timestamp}-{suffix}"
        )
        suffix += 1
    filepath.replace(archive)
    return archive


def _download_attempt(
    url: str,
    part_path: Path,
    description: str,
    expected_size: Optional[int],
    expected_sha256: Optional[str],
    timeout: float,
) -> None:
    """Stream one complete response into the part file and validate it."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "rnaformer-mcp-model-manager/1.0"},
    )
    if part_path.exists():
        part_path.unlink()

    progress_bar = DownloadProgressBar(description)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_length = response.headers.get("Content-Length")
        if (
            content_length is not None
            and expected_size is not None
            and int(content_length) != expected_size
        ):
            raise ValueError(
                f"Content-Length {content_length} does not match expected "
                f"size {expected_size}"
            )

        downloaded = 0
        with open(part_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if expected_size is not None and downloaded > expected_size:
                    raise ValueError(
                        f"Downloaded data exceeds expected size {expected_size}"
                    )
                output.write(chunk)
                progress_bar.update(downloaded, expected_size)
            output.flush()
            os.fsync(output.fileno())

    valid, actual_size, actual_sha256 = validate_file(
        part_path,
        expected_size,
        expected_sha256,
    )
    if not valid:
        details = f"{actual_size} bytes"
        if actual_sha256 is not None:
            details += f", sha256 {actual_sha256}"
        raise ValueError(f"validation failed ({details})")


def download_file(
    url: str,
    filepath: Union[str, Path],
    description: Optional[str] = None,
    *,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    timeout: float = 30,
    retry_attempts: int = 3,
    retry_delay: float = 0.5,
) -> bool:
    """Atomically download and validate an artifact, retrying failures."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    part_path = filepath.with_name(f"{filepath.name}.part")
    label = description or f"Downloading {filepath.name}"

    if filepath.exists():
        valid, _, _ = validate_file(filepath, expected_size, expected_sha256)
        if valid:
            print(f"File already exists and is valid: {filepath}")
            return True
        archive = _archive_corrupt_file(filepath)
        print(f"Archived corrupt file: {archive}")

    attempts = max(1, int(retry_attempts))
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            _download_attempt(
                url,
                part_path,
                label,
                expected_size,
                expected_sha256,
                timeout,
            )
            os.replace(part_path, filepath)
            print()
            print(f"Downloaded and verified: {filepath}")
            return True
        except Exception as exc:
            last_error = exc
            if part_path.exists():
                part_path.unlink()
            print(f"\nDownload attempt {attempt}/{attempts} failed for {url}: {exc}")
            if attempt < attempts and retry_delay:
                time.sleep(retry_delay)

    print(f"Error downloading {url}: {last_error}")
    return False


def verify_file_integrity(
    filepath: Union[str, Path],
    expected_hash: Optional[str] = None,
    expected_size: Optional[int] = None,
) -> bool:
    """Verify an artifact using its SHA-256 digest and optional exact size."""
    filepath = Path(filepath)
    valid, _, actual_hash = validate_file(filepath, expected_size, expected_hash)
    if valid:
        print(f"File integrity verified: {filepath}")
        return True

    print(f"File integrity check failed: {filepath}")
    if expected_hash:
        print(f"  Expected SHA-256: {expected_hash}")
        print(f"  Got SHA-256: {actual_hash}")
    return False


def get_file_size(filepath: Union[str, Path]) -> int:
    """Get file size in bytes."""
    filepath = Path(filepath)
    return filepath.stat().st_size if filepath.exists() else 0


def format_bytes(size_bytes: int) -> str:
    """Format bytes as human-readable string."""
    if size_bytes == 0:
        return "0 B"

    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def list_available_models() -> Dict[str, Any]:
    """List all available models with their information."""
    return {
        "models": MODELS_INFO,
        "total_models": len(MODELS_INFO),
        "total_size_bytes": sum(
            info["state_size_bytes"] + info["config_size_bytes"]
            for info in MODELS_INFO.values()
        ),
    }


def list_available_datasets() -> Dict[str, Any]:
    """List all available datasets with their information."""
    return {
        "datasets": DATASETS_INFO,
        "total_datasets": len(DATASETS_INFO),
        "total_size_bytes": sum(
            info["size_bytes"] for info in DATASETS_INFO.values()
        ),
    }


def _artifact_status(
    filepath: Path,
    expected_size: int,
    expected_sha256: str,
) -> Dict[str, Any]:
    exists = filepath.is_file()
    valid, actual_size, actual_sha256 = validate_file(
        filepath,
        expected_size,
        expected_sha256,
    )
    return {
        "path": str(filepath),
        "exists": exists,
        "expected_size_bytes": expected_size,
        "size_bytes": actual_size,
        "size_formatted": format_bytes(actual_size),
        "expected_sha256": expected_sha256,
        "sha256": actual_sha256,
        "sha256_valid": actual_sha256 == expected_sha256,
        "valid": valid,
    }


def check_download_status(config: Dict[str, Any]) -> Dict[str, Any]:
    """Check artifacts using exact size and SHA-256 validation."""
    models_dir = Path(config['models_dir'])
    data_dir = Path(config['data_dir'])

    status = {
        "models": {},
        "datasets": {},
        "total_disk_usage": 0,
        "summary": {
            "models_downloaded": 0,
            "datasets_downloaded": 0,
            "total_files": 0,
            "total_size_mb": 0
        }
    }

    for model_name, model_info in MODELS_INFO.items():
        state_path = models_dir / model_info["state_dict_file"]
        config_path = models_dir / model_info["config_file"]
        state = _artifact_status(
            state_path,
            model_info["state_size_bytes"],
            model_info["state_sha256"],
        )
        model_config = _artifact_status(
            config_path,
            model_info["config_size_bytes"],
            model_info["config_sha256"],
        )
        total_size = state["size_bytes"] + model_config["size_bytes"]
        status["total_disk_usage"] += total_size

        status["models"][model_name] = {
            "state_dict_exists": state["exists"],
            "config_exists": model_config["exists"],
            "state_dict_path": state["path"],
            "config_path": model_config["path"],
            "state_dict": state,
            "config": model_config,
            "total_size_bytes": total_size,
            "total_size_formatted": format_bytes(total_size),
            "complete": state["valid"] and model_config["valid"],
        }

        if status["models"][model_name]["complete"]:
            status["summary"]["models_downloaded"] += 1
        status["summary"]["total_files"] += (
            (1 if state["exists"] else 0)
            + (1 if model_config["exists"] else 0)
        )

    for dataset_name, dataset_info in DATASETS_INFO.items():
        dataset_files = []
        total_size = 0

        for file_name in dataset_info["files"]:
            file_path = data_dir / file_name
            file_status = _artifact_status(
                file_path,
                dataset_info["size_bytes"],
                dataset_info["sha256"],
            )
            file_status["name"] = file_name
            dataset_files.append(file_status)
            total_size += file_status["size_bytes"]

        status["total_disk_usage"] += total_size
        status["datasets"][dataset_name] = {
            "files": dataset_files,
            "complete": bool(dataset_files)
            and all(file_status["valid"] for file_status in dataset_files),
            "total_size_bytes": total_size,
            "total_size_formatted": format_bytes(total_size)
        }

        if status["datasets"][dataset_name]["complete"]:
            status["summary"]["datasets_downloaded"] += 1
        status["summary"]["total_files"] += len(
            [f for f in dataset_files if f["exists"]]
        )

    status["summary"]["total_size_mb"] = status["total_disk_usage"] / (1024 * 1024)
    status["total_disk_usage_formatted"] = format_bytes(status["total_disk_usage"])

    return status


def create_sample_files(config: Dict[str, Any]) -> Dict[str, Any]:
    """Create sample configuration and data files."""
    models_dir = Path(config['models_dir'])
    data_dir = Path(config['data_dir'])

    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    created_files = []
    skipped_files = []

    # Create sample config file
    sample_config = {
        "model": {
            "name": "RNAformer_32M",
            "max_length": 1024,
            "d_model": 768,
            "n_heads": 12,
            "n_layers": 12
        },
        "training": {
            "learning_rate": 1e-4,
            "batch_size": 8,
            "max_epochs": 100
        },
        "data": {
            "validation_split": 0.1,
            "test_split": 0.1
        }
    }

    config_path = models_dir / "sample_config.yml"
    if config_path.exists():
        skipped_files.append(str(config_path))
    else:
        with open(config_path, 'w') as f:
            import yaml
            yaml.dump(sample_config, f, default_flow_style=False)
        created_files.append(str(config_path))

    # Create sample sequence file
    sample_sequences = [
        "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA",
        "GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA",
        "CGCCAGGAUAAGCCUGGCGCGGUCCGCGGCGCCGUUGACUUGUGUGUGUUGGGGCAGA",
        "AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC",
        "UGAGAGCCUAGAGCGCGGGCGCGGGCGCGGUCGGGUUCGGGCGCGGGCGCGCUCUGGCGCGGGCGCGGGCG"
    ]

    sequences_path = data_dir / "sample_sequences.txt"
    if sequences_path.exists():
        skipped_files.append(str(sequences_path))
    else:
        with open(sequences_path, 'w') as f:
            for i, seq in enumerate(sample_sequences):
                f.write(f">sample_sequence_{i+1}\n{seq}\n")
        created_files.append(str(sequences_path))

    return {
        "created_files": created_files,
        "skipped_files": skipped_files,
        "total_files": len(created_files),
        "total_skipped": len(skipped_files),
        "config_path": str(config_path),
        "sequences_path": str(sequences_path)
    }

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_rna_model_manager(
    action: str,
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Manage RNAformer models and datasets.

    Args:
        action: Action to perform ('list_models', 'list_datasets', 'download', 'status', 'create_samples')
        model_name: Specific model to download (if action is 'download')
        dataset_name: Specific dataset to download (if action is 'download')
        output_file: Path to save output (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - status: 'success', 'partial', or 'error'
            - result: Action results
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_rna_model_manager("list_models", output_file="models.json")
        >>> print(result['result']['total_models'])
    """
    output_path = resolve_output_path(output_file) if output_file else None

    # Setup
    config = normalize_manager_config(config, **kwargs)

    print(f"Action: {action}")
    if model_name:
        print(f"Model: {model_name}")
    if dataset_name:
        print(f"Dataset: {dataset_name}")

    # Ensure directories exist
    models_dir = Path(config['models_dir'])
    data_dir = Path(config['data_dir'])
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Execute action
    result = {}
    action_status = "success"

    if action == 'list_models':
        result = list_available_models()
        print(f"\nAvailable RNAformer Models ({result['total_models']}):")
        for name, info in result['models'].items():
            print(f"  {name}: {info['description']}")
            size_bytes = info['state_size_bytes'] + info['config_size_bytes']
            print(f"    Size: {format_bytes(size_bytes)} ({size_bytes} bytes)")

    elif action == 'list_datasets':
        result = list_available_datasets()
        print(f"\nAvailable Datasets ({result['total_datasets']}):")
        for name, info in result['datasets'].items():
            print(f"  {name}: {info['description']}")
            print(
                f"    Size: {format_bytes(info['size_bytes'])} "
                f"({info['size_bytes']} bytes)"
            )

    elif action == 'status':
        result = check_download_status(config)
        print("\nDownload Status Report:")
        print(f"Models downloaded: {result['summary']['models_downloaded']}/{len(MODELS_INFO)}")
        print(f"Datasets downloaded: {result['summary']['datasets_downloaded']}/{len(DATASETS_INFO)}")
        print(f"Total files: {result['summary']['total_files']}")
        print(f"Total disk usage: {result['total_disk_usage_formatted']}")

        print("\nModels:")
        for name, info in result['models'].items():
            status = "✓" if info['complete'] else "✗"
            print(f"  {name}: {status} ({info['total_size_formatted']})")

    elif action == 'download':
        if not model_name and not dataset_name:
            raise ValueError("Must specify either --model or --dataset for download action")

        result = {
            "status": "pending",
            "success": False,
            "downloads": [],
            "errors": [],
        }
        base_url = str(config['base_url']).rstrip('/')

        if model_name:
            if model_name not in MODELS_INFO:
                raise ValueError(f"Unknown model: {model_name}")

            model_info = MODELS_INFO[model_name]

            state_url = f"{base_url}/{model_info['url_state']}"
            state_path = models_dir / model_info['state_dict_file']

            print(f"Downloading {model_name} state dict...")
            if download_file(
                state_url,
                state_path,
                f"State dict: {model_name}",
                expected_size=model_info['state_size_bytes'],
                expected_sha256=model_info['state_sha256'],
                timeout=config['timeout'],
                retry_attempts=config['retry_attempts'],
                retry_delay=config['retry_delay'],
            ):
                result['downloads'].append(str(state_path))
            else:
                result['errors'].append(f"Failed to download state dict: {state_path}")

            config_url = f"{base_url}/{model_info['url_config']}"
            config_path = models_dir / model_info['config_file']

            print(f"Downloading {model_name} config...")
            if download_file(
                config_url,
                config_path,
                f"Config: {model_name}",
                expected_size=model_info['config_size_bytes'],
                expected_sha256=model_info['config_sha256'],
                timeout=config['timeout'],
                retry_attempts=config['retry_attempts'],
                retry_delay=config['retry_delay'],
            ):
                result['downloads'].append(str(config_path))
            else:
                result['errors'].append(f"Failed to download config: {config_path}")

        if dataset_name:
            if dataset_name not in DATASETS_INFO:
                raise ValueError(f"Unknown dataset: {dataset_name}")

            dataset_info = DATASETS_INFO[dataset_name]

            for file_name in dataset_info['files']:
                file_url = f"{base_url}/{dataset_info['url']}"
                file_path = data_dir / file_name

                print(f"Downloading {dataset_name} dataset file: {file_name}")
                if download_file(
                    file_url,
                    file_path,
                    f"Dataset: {file_name}",
                    expected_size=dataset_info['size_bytes'],
                    expected_sha256=dataset_info['sha256'],
                    timeout=config['timeout'],
                    retry_attempts=config['retry_attempts'],
                    retry_delay=config['retry_delay'],
                ):
                    result['downloads'].append(str(file_path))
                else:
                    result['errors'].append(f"Failed to download dataset file: {file_path}")

        if result['errors']:
            action_status = "partial" if result['downloads'] else "error"
        result['status'] = action_status
        result['success'] = action_status == "success"

    elif action == 'create_samples':
        result = create_sample_files(config)
        print("Sample files created:")
        for file_path in result['created_files']:
            print(f"  {file_path}")
        if result['skipped_files']:
            print("Existing sample files preserved:")
            for file_path in result['skipped_files']:
                print(f"  {file_path}")

    else:
        raise ValueError(f"Unknown action: {action}")

    # Save output if requested
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = {
            'status': action_status,
            'result': result,
            'metadata': {
                'action': action,
                'model_name': model_name,
                'dataset_name': dataset_name,
                'config': config,
                'timestamp': time.time()
            }
        }

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"\nResults saved to: {output_path}")

    return {
        "status": action_status,
        "result": result,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "action": action,
            "model_name": model_name,
            "dataset_name": dataset_name,
            "config": config
        }
    }


# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--action', '-a',
        required=True,
        choices=['list_models', 'list_datasets', 'download', 'status', 'create_samples'],
        help='Action to perform'
    )
    parser.add_argument(
        '--model', '-m',
        choices=list(MODELS_INFO.keys()),
        help='Model to download (for download action)'
    )
    parser.add_argument(
        '--dataset', '-d',
        choices=list(DATASETS_INFO.keys()),
        help=(
            'Dataset artifact to download (for download action); '
            'evaluation selectors are chosen when evaluating test_sets'
        )
    )
    parser.add_argument(
        '--output', '-o',
        help='Output file path (JSON format)'
    )
    parser.add_argument(
        '--config', '-c',
        help='Config file (JSON format) to override defaults'
    )
    parser.add_argument(
        '--base_dir',
        help='Base directory for models and data'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print detailed information'
    )

    args = parser.parse_args()

    try:
        # Load config if provided
        config = None
        if args.config:
            with open(args.config) as f:
                config = json.load(f)

        # Override with CLI arguments
        cli_overrides = {}
        if args.base_dir:
            cli_overrides['base_dir'] = args.base_dir
            cli_overrides['models_dir'] = f"{args.base_dir}/models"
            cli_overrides['data_dir'] = f"{args.base_dir}/data"

        # Run management action
        result = run_rna_model_manager(
            action=args.action,
            model_name=args.model,
            dataset_name=args.dataset,
            output_file=args.output,
            config=config,
            **cli_overrides
        )

        if result.get('status') != 'success':
            print(
                f"Error: {args.action} finished with status "
                f"{result.get('status', 'error')}"
            )
            for error in result.get('result', {}).get('errors', []):
                print(f"  {error}")
            return 1

        if result.get('output_file'):
            print(f"Success: Results saved to {result['output_file']}")
        else:
            print(f"Success: {args.action.replace('_', ' ').title()} completed")

        return 0

    except Exception as e:
        print(f"❌ Error during {args.action}: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
