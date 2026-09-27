#!/usr/bin/env python3
"""
Script: rna_model_manager.py
Description: Download and manage RNAformer models and datasets

Original Use Case: examples/use_case_3_download_models.py
Dependencies Removed: All functions inlined, no repo dependencies

Usage:
    python scripts/rna_model_manager.py --action <action> [--model <model_name>] [--output <output_file>]

Example:
    python scripts/rna_model_manager.py --action list_models --output models_info.json
    python scripts/rna_model_manager.py --action download --model intra_family
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
from pathlib import Path
from typing import Union, Optional, Dict, Any, List
import json
import os
import sys
import urllib.request
import hashlib
import time

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "base_dir": "examples",
    "models_dir": "examples/models",
    "data_dir": "examples/data",
    "base_url": "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer",
    "timeout": 30,
    "verify_integrity": True
}

# Available models and datasets (inlined from original script)
MODELS_INFO = {
    "biophysical": {
        "description": "RNAformer 32M trained on biophysical model data",
        "state_dict_file": "RNAformer_32M_state_dict_biophysical_model.pth",
        "config_file": "RNAformer_32M_config_biophysical_model.yml",
        "url_state": "32M_biophysical_model/RNAformer_32M_state_dict_biophysical_model.pth",
        "url_config": "32M_biophysical_model/RNAformer_32M_config_biophysical_model.yml",
        "size_mb": 125
    },
    "bprna": {
        "description": "RNAformer 32M trained on BPRNA dataset",
        "state_dict_file": "RNAformer_32M_state_dict_bprna.pth",
        "config_file": "RNAformer_32M_config_bprna.yml",
        "url_state": "32M_bprna/RNAformer_32M_state_dict_bprna.pth",
        "url_config": "32M_bprna/RNAformer_32M_config_bprna.yml",
        "size_mb": 125
    },
    "intra_family": {
        "description": "RNAformer 32M fine-tuned on intra-family data",
        "state_dict_file": "RNAformer_32M_state_dict_intra_family_finetuned.pth",
        "config_file": "RNAformer_32M_config_intra_family_finetuned.yml",
        "url_state": "32M_intra_family_finetuned/RNAformer_32M_state_dict_intra_family_finetuned.pth",
        "url_config": "32M_intra_family_finetuned/RNAformer_32M_config_intra_family_finetuned.yml",
        "size_mb": 125
    },
    "inter_family": {
        "description": "RNAformer 32M fine-tuned on inter-family data",
        "state_dict_file": "RNAformer_32M_state_dict_inter_family_finetuned.pth",
        "config_file": "RNAformer_32M_config_inter_family_finetuned.yml",
        "url_state": "32M_inter_family_finetuned/RNAformer_32M_state_dict_inter_family_finetuned.pth",
        "url_config": "32M_inter_family_finetuned/RNAformer_32M_config_inter_family_finetuned.yml",
        "size_mb": 125
    }
}

DATASETS_INFO = {
    "biophysical_model": {
        "description": "Synthetic biophysical model data",
        "files": ["biophysical_model.pkl"],
        "url": "datasets/biophysical_model.pkl",
        "size_mb": 50
    },
    "bprna": {
        "description": "BPRNA benchmark dataset",
        "files": ["bprna_train.pkl", "bprna_test.pkl"],
        "url": "datasets/bprna",
        "size_mb": 30
    },
    "experimental_pretrain": {
        "description": "Experimental data for pretraining",
        "files": ["experimental_pretrain.pkl"],
        "url": "datasets/experimental_pretrain.pkl",
        "size_mb": 200
    },
    "pdb_ts1": {
        "description": "PDB test set 1",
        "files": ["pdb_ts1.pkl"],
        "url": "datasets/pdb_ts1.pkl",
        "size_mb": 15
    },
    "pdb_ts2": {
        "description": "PDB test set 2",
        "files": ["pdb_ts2.pkl"],
        "url": "datasets/pdb_ts2.pkl",
        "size_mb": 12
    },
    "pdb_ts3": {
        "description": "PDB test set 3",
        "files": ["pdb_ts3.pkl"],
        "url": "datasets/pdb_ts3.pkl",
        "size_mb": 18
    }
}

# ==============================================================================
# Inlined Utility Functions (simplified from original)
# ==============================================================================
class DownloadProgressBar:
    """Simple progress bar for downloads (inlined from tqdm usage)."""

    def __init__(self, description="Downloading"):
        self.description = description
        self.last_percent = 0

    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize:
            percent = min(100, (b * bsize * 100) // tsize)
            if percent != self.last_percent:
                print(f"\r{self.description}: {percent}%", end='', flush=True)
                self.last_percent = percent


def download_file(url: str, filepath: Union[str, Path], description: Optional[str] = None) -> bool:
    """Download a file with progress indicator. Inlined from original."""
    filepath = Path(filepath)

    if filepath.exists():
        print(f"File already exists: {filepath}")
        return True

    # Create directory if it doesn't exist
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        progress_bar = DownloadProgressBar(description or f"Downloading {filepath.name}")
        urllib.request.urlretrieve(url, filepath, reporthook=progress_bar.update_to)
        print()  # New line after progress
        print(f"Downloaded: {filepath}")
        return True

    except Exception as e:
        print(f"\nError downloading {url}: {e}")
        if filepath.exists():
            filepath.unlink()
        return False


def verify_file_integrity(filepath: Union[str, Path], expected_hash: Optional[str] = None) -> bool:
    """Verify file integrity if hash is provided. Inlined from original."""
    if not expected_hash:
        return True

    filepath = Path(filepath)
    if not filepath.exists():
        return False

    # Calculate MD5 hash
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)

    calculated_hash = hash_md5.hexdigest()

    if calculated_hash == expected_hash:
        print(f"✓ File integrity verified: {filepath}")
        return True
    else:
        print(f"✗ File integrity check failed: {filepath}")
        print(f"  Expected: {expected_hash}")
        print(f"  Got: {calculated_hash}")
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
        "total_size_mb": sum(info["size_mb"] for info in MODELS_INFO.values())
    }


def list_available_datasets() -> Dict[str, Any]:
    """List all available datasets with their information."""
    return {
        "datasets": DATASETS_INFO,
        "total_datasets": len(DATASETS_INFO),
        "total_size_mb": sum(info["size_mb"] for info in DATASETS_INFO.values())
    }


def check_download_status(config: Dict[str, Any]) -> Dict[str, Any]:
    """Check which models and datasets are already downloaded."""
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

    # Check models
    for model_name, model_info in MODELS_INFO.items():
        state_path = models_dir / model_info["state_dict_file"]
        config_path = models_dir / model_info["config_file"]

        state_exists = state_path.exists()
        config_exists = config_path.exists()

        total_size = get_file_size(state_path) + get_file_size(config_path)
        status["total_disk_usage"] += total_size

        status["models"][model_name] = {
            "state_dict_exists": state_exists,
            "config_exists": config_exists,
            "state_dict_path": str(state_path),
            "config_path": str(config_path),
            "total_size_bytes": total_size,
            "total_size_formatted": format_bytes(total_size),
            "complete": state_exists and config_exists
        }

        if state_exists and config_exists:
            status["summary"]["models_downloaded"] += 1
        status["summary"]["total_files"] += (1 if state_exists else 0) + (1 if config_exists else 0)

    # Check datasets
    for dataset_name, dataset_info in DATASETS_INFO.items():
        dataset_files = []
        total_size = 0
        all_exist = True

        for file_name in dataset_info["files"]:
            file_path = data_dir / file_name
            exists = file_path.exists()
            size = get_file_size(file_path) if exists else 0

            dataset_files.append({
                "name": file_name,
                "path": str(file_path),
                "exists": exists,
                "size_bytes": size,
                "size_formatted": format_bytes(size)
            })

            total_size += size
            if not exists:
                all_exist = False

        status["total_disk_usage"] += total_size
        status["datasets"][dataset_name] = {
            "files": dataset_files,
            "complete": all_exist,
            "total_size_bytes": total_size,
            "total_size_formatted": format_bytes(total_size)
        }

        if all_exist:
            status["summary"]["datasets_downloaded"] += 1
        status["summary"]["total_files"] += len([f for f in dataset_files if f["exists"]])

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
    with open(sequences_path, 'w') as f:
        for i, seq in enumerate(sample_sequences):
            f.write(f">sample_sequence_{i+1}\n{seq}\n")
    created_files.append(str(sequences_path))

    return {
        "created_files": created_files,
        "total_files": len(created_files),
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
            - result: Action results
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_rna_model_manager("list_models", output_file="models.json")
        >>> print(result['result']['total_models'])
    """
    # Setup
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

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

    if action == 'list_models':
        result = list_available_models()
        print(f"\nAvailable RNAformer Models ({result['total_models']}):")
        for name, info in result['models'].items():
            print(f"  {name}: {info['description']}")
            print(f"    Size: {info['size_mb']} MB")

    elif action == 'list_datasets':
        result = list_available_datasets()
        print(f"\nAvailable Datasets ({result['total_datasets']}):")
        for name, info in result['datasets'].items():
            print(f"  {name}: {info['description']}")
            print(f"    Size: {info['size_mb']} MB")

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

        result = {"downloads": [], "errors": []}

        if model_name:
            if model_name not in MODELS_INFO:
                raise ValueError(f"Unknown model: {model_name}")

            model_info = MODELS_INFO[model_name]
            base_url = config['base_url']

            # Download state dict
            state_url = f"{base_url}/{model_info['url_state']}"
            state_path = models_dir / model_info['state_dict_file']

            print(f"Downloading {model_name} state dict...")
            if download_file(state_url, state_path, f"State dict: {model_name}"):
                result['downloads'].append(str(state_path))
            else:
                result['errors'].append(f"Failed to download state dict: {state_path}")

            # Download config
            config_url = f"{base_url}/{model_info['url_config']}"
            config_path = models_dir / model_info['config_file']

            print(f"Downloading {model_name} config...")
            if download_file(config_url, config_path, f"Config: {model_name}"):
                result['downloads'].append(str(config_path))
            else:
                result['errors'].append(f"Failed to download config: {config_path}")

        if dataset_name:
            if dataset_name not in DATASETS_INFO:
                raise ValueError(f"Unknown dataset: {dataset_name}")

            dataset_info = DATASETS_INFO[dataset_name]
            base_url = config['base_url']

            for file_name in dataset_info['files']:
                file_url = f"{base_url}/{dataset_info['url']}"
                if len(dataset_info['files']) == 1:
                    file_path = data_dir / file_name
                else:
                    file_path = data_dir / file_name

                print(f"Downloading {dataset_name} dataset file: {file_name}")
                if download_file(file_url, file_path, f"Dataset: {file_name}"):
                    result['downloads'].append(str(file_path))
                else:
                    result['errors'].append(f"Failed to download dataset file: {file_path}")

    elif action == 'create_samples':
        result = create_sample_files(config)
        print("Sample files created:")
        for file_path in result['created_files']:
            print(f"  {file_path}")

    else:
        raise ValueError(f"Unknown action: {action}")

    # Save output if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = {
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
        help='Dataset to download (for download action)'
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

        if result.get('output_file'):
            print(f"✅ Success: Results saved to {result['output_file']}")
        else:
            print(f"✅ Success: {args.action.replace('_', ' ').title()} completed")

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