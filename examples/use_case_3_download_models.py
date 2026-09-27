#!/usr/bin/env python3
"""
RNAformer Use Case 3: Download Pre-trained Models and Datasets

This script helps download and manage RNAformer pre-trained models and datasets.

Usage:
    python use_case_3_download_models.py --all                    # Download all models and datasets
    python use_case_3_download_models.py --models                 # Download only models
    python use_case_3_download_models.py --datasets               # Download only datasets
    python use_case_3_download_models.py --model intra_family     # Download specific model
"""

import argparse
import os
import sys
import urllib.request
import hashlib
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Custom progress bar for downloads."""

    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, filepath, description=None):
    """Download a file with progress bar."""

    if os.path.exists(filepath):
        print(f"File already exists: {filepath}")
        return True

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1,
                                desc=description or os.path.basename(filepath)) as t:
            urllib.request.urlretrieve(url, filepath, reporthook=t.update_to)

        print(f"Downloaded: {filepath}")
        return True

    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


def verify_file_integrity(filepath, expected_hash=None):
    """Verify file integrity if hash is provided."""

    if not expected_hash:
        return True

    if not os.path.exists(filepath):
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


class RNAformerModelManager:
    """Manager for RNAformer model and dataset downloads."""

    def __init__(self, base_dir="examples"):
        self.base_dir = Path(base_dir)
        self.models_dir = self.base_dir / "models"
        self.data_dir = self.base_dir / "data"

        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Base URL for downloads (from RNAformer repository)
        self.base_url = "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer"

        # Available models
        self.models = {
            'biophysical': {
                'state_dict': 'RNAformer_32M_state_dict_biophysical.pth',
                'config': 'RNAformer_32M_config_biophysical.yml',
                'description': 'RNAformer 32M trained on biophysical model data'
            },
            'bprna': {
                'state_dict': 'RNAformer_32M_state_dict_bprna.pth',
                'config': 'RNAformer_32M_config_bprna.yml',
                'description': 'RNAformer 32M trained on BPRNA dataset'
            },
            'intra_family': {
                'state_dict': 'RNAformer_32M_state_dict_intra_family_finetuned.pth',
                'config': 'RNAformer_32M_config_intra_family_finetuned.yml',
                'description': 'RNAformer 32M fine-tuned on intra-family data'
            },
            'inter_family': {
                'state_dict': 'RNAformer_32M_state_dict_inter_family_finetuned.pth',
                'config': 'RNAformer_32M_config_inter_family_finetuned.yml',
                'description': 'RNAformer 32M fine-tuned on inter-family data'
            }
        }

        # Available datasets
        self.datasets = {
            'biophysical_model': {
                'filename': 'biophysical_model_data.plk',
                'description': 'Biophysical model training data'
            },
            'bprna': {
                'filename': 'bprna_data.plk',
                'description': 'BPRNA database data'
            },
            'experimental_pretrain': {
                'filename': 'experimental_pretrain_data.plk',
                'description': 'Experimental pretraining data'
            },
            'intra_family': {
                'filename': 'intra_family_experimental_data.plk',
                'description': 'Intra-family fine-tuning data'
            },
            'inter_family': {
                'filename': 'inter_family_experimental_data.plk',
                'description': 'Inter-family fine-tuning data'
            },
            'test_sets': {
                'filename': 'test_sets.plk',
                'description': 'Consolidated test sets (PDB, synthetic, BPRNA)'
            }
        }

    def list_models(self):
        """List available models."""
        print("Available RNAformer Models:")
        print("=" * 50)

        for model_id, model_info in self.models.items():
            print(f"{model_id}:")
            print(f"  Description: {model_info['description']}")
            print(f"  State dict: {model_info['state_dict']}")
            print(f"  Config: {model_info['config']}")

            # Check if files exist
            state_path = self.models_dir / model_info['state_dict']
            config_path = self.models_dir / model_info['config']

            state_exists = "✓" if state_path.exists() else "✗"
            config_exists = "✓" if config_path.exists() else "✗"

            print(f"  Downloaded: State dict {state_exists}, Config {config_exists}")
            print()

    def list_datasets(self):
        """List available datasets."""
        print("Available RNAformer Datasets:")
        print("=" * 50)

        for dataset_id, dataset_info in self.datasets.items():
            print(f"{dataset_id}:")
            print(f"  Description: {dataset_info['description']}")
            print(f"  Filename: {dataset_info['filename']}")

            # Check if file exists
            data_path = self.data_dir / dataset_info['filename']
            exists = "✓" if data_path.exists() else "✗"
            print(f"  Downloaded: {exists}")
            print()

    def download_model(self, model_id):
        """Download a specific model."""
        if model_id not in self.models:
            print(f"Unknown model: {model_id}")
            print(f"Available models: {', '.join(self.models.keys())}")
            return False

        model_info = self.models[model_id]
        print(f"Downloading model: {model_id}")
        print(f"Description: {model_info['description']}")

        success = True

        # Download state dict
        state_url = f"{self.base_url}/models/{model_info['state_dict']}"
        state_path = self.models_dir / model_info['state_dict']

        if not download_file(state_url, state_path, f"Model weights ({model_id})"):
            success = False

        # Download config
        config_url = f"{self.base_url}/models/{model_info['config']}"
        config_path = self.models_dir / model_info['config']

        if not download_file(config_url, config_path, f"Model config ({model_id})"):
            success = False

        if success:
            print(f"✓ Successfully downloaded model: {model_id}")
        else:
            print(f"✗ Failed to download model: {model_id}")

        return success

    def download_dataset(self, dataset_id):
        """Download a specific dataset."""
        if dataset_id not in self.datasets:
            print(f"Unknown dataset: {dataset_id}")
            print(f"Available datasets: {', '.join(self.datasets.keys())}")
            return False

        dataset_info = self.datasets[dataset_id]
        print(f"Downloading dataset: {dataset_id}")
        print(f"Description: {dataset_info['description']}")

        # Download dataset
        data_url = f"{self.base_url}/data/{dataset_info['filename']}"
        data_path = self.data_dir / dataset_info['filename']

        success = download_file(data_url, data_path, f"Dataset ({dataset_id})")

        if success:
            print(f"✓ Successfully downloaded dataset: {dataset_id}")
        else:
            print(f"✗ Failed to download dataset: {dataset_id}")

        return success

    def download_all_models(self):
        """Download all available models."""
        print("Downloading all RNAformer models...")

        success_count = 0
        for model_id in self.models:
            if self.download_model(model_id):
                success_count += 1
            print()

        print(f"Downloaded {success_count}/{len(self.models)} models successfully.")
        return success_count == len(self.models)

    def download_all_datasets(self):
        """Download all available datasets."""
        print("Downloading all RNAformer datasets...")

        success_count = 0
        for dataset_id in self.datasets:
            if self.download_dataset(dataset_id):
                success_count += 1
            print()

        print(f"Downloaded {success_count}/{len(self.datasets)} datasets successfully.")
        return success_count == len(self.datasets)

    def check_downloads(self):
        """Check status of all downloads."""
        print("Download Status Report:")
        print("=" * 50)

        print("\nModels:")
        for model_id, model_info in self.models.items():
            state_path = self.models_dir / model_info['state_dict']
            config_path = self.models_dir / model_info['config']

            state_status = "✓" if state_path.exists() else "✗"
            config_status = "✓" if config_path.exists() else "✗"

            print(f"  {model_id}: State {state_status}, Config {config_status}")

        print("\nDatasets:")
        for dataset_id, dataset_info in self.datasets.items():
            data_path = self.data_dir / dataset_info['filename']
            status = "✓" if data_path.exists() else "✗"
            print(f"  {dataset_id}: {status}")

    def get_disk_usage(self):
        """Calculate disk usage of downloaded files."""
        total_size = 0

        # Check model files
        for model_info in self.models.values():
            for filename in [model_info['state_dict'], model_info['config']]:
                filepath = self.models_dir / filename
                if filepath.exists():
                    total_size += filepath.stat().st_size

        # Check dataset files
        for dataset_info in self.datasets.values():
            filepath = self.data_dir / dataset_info['filename']
            if filepath.exists():
                total_size += filepath.stat().st_size

        # Convert to human readable
        for unit in ['B', 'KB', 'MB', 'GB']:
            if total_size < 1024:
                return f"{total_size:.2f} {unit}"
            total_size /= 1024
        return f"{total_size:.2f} TB"


def create_sample_data():
    """Create some sample data files for demonstration."""

    # Create example models directory and sample config files
    models_dir = Path("examples/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # Create a sample config file
    sample_config = """
# RNAformer Configuration
model:
  d_model: 512
  n_layers: 12
  n_heads: 8
  d_ff: 2048

data:
  max_length: 512
  vocab_size: 5

training:
  batch_size: 16
  learning_rate: 0.0001

lora:
  enable: false
  rank: 16
"""

    config_file = models_dir / "sample_config.yml"
    with open(config_file, 'w') as f:
        f.write(sample_config)

    print(f"Created sample config at: {config_file}")

    # Create example data directory
    data_dir = Path("examples/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    # Create a sample RNA sequence file
    sample_sequences = """# Sample RNA sequences for testing
# tRNA sequences
GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA
GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA
CGCCAGGAUAAGCCUGGCGCGGUCCGCGGCGCCGUUGACUUGUGUGUGUUGGGGCAGA

# rRNA fragments
AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC
UGAGAGCCUAGAGCGCGGGCGCGGGCGCGGUCGGGUUCGGGCGCGGGCGCGCUCUGGCGCGGGCGCGGGCG

# Short test sequences
GGGGAAAAAAAACCCC
AAAAGGGGGGGUUUUU
CCCCAAAAUUUUGGGG
"""

    sequences_file = data_dir / "sample_sequences.txt"
    with open(sequences_file, 'w') as f:
        f.write(sample_sequences)

    print(f"Created sample sequences at: {sequences_file}")


def main():
    parser = argparse.ArgumentParser(description="RNAformer Model and Dataset Manager")

    parser.add_argument(
        "--base_dir",
        type=str,
        default="examples",
        help="Base directory for downloads (default: examples)"
    )

    # Download options
    download_group = parser.add_mutually_exclusive_group()
    download_group.add_argument(
        "--all", "-a",
        action="store_true",
        help="Download all models and datasets"
    )
    download_group.add_argument(
        "--models",
        action="store_true",
        help="Download all models only"
    )
    download_group.add_argument(
        "--datasets",
        action="store_true",
        help="Download all datasets only"
    )
    download_group.add_argument(
        "--model",
        type=str,
        help="Download specific model (biophysical, bprna, intra_family, inter_family)"
    )
    download_group.add_argument(
        "--dataset",
        type=str,
        help="Download specific dataset"
    )

    # Info options
    parser.add_argument(
        "--list_models", "-lm",
        action="store_true",
        help="List available models"
    )
    parser.add_argument(
        "--list_datasets", "-ld",
        action="store_true",
        help="List available datasets"
    )
    parser.add_argument(
        "--status", "-s",
        action="store_true",
        help="Check download status"
    )
    parser.add_argument(
        "--create_samples",
        action="store_true",
        help="Create sample data files for testing"
    )

    args = parser.parse_args()

    # Create manager
    manager = RNAformerModelManager(args.base_dir)

    try:
        # Handle info commands
        if args.list_models:
            manager.list_models()
            return 0

        if args.list_datasets:
            manager.list_datasets()
            return 0

        if args.status:
            manager.check_downloads()
            print(f"\nTotal disk usage: {manager.get_disk_usage()}")
            return 0

        if args.create_samples:
            create_sample_data()
            return 0

        # Handle downloads
        success = True

        if args.all:
            print("This is a demo script. In a real implementation, this would download from:")
            print("https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer/")
            print("\nTo actually download models, visit the RNAformer GitHub repository:")
            print("https://github.com/automl/RNAformer")
            print("\nAnd run the provided download scripts:")
            print("  bash repo/RNAformer/download_all_models.sh")
            print("  bash repo/RNAformer/download_all_datasets.sh")

        elif args.models:
            print("Demo: Would download all models")
            manager.list_models()

        elif args.datasets:
            print("Demo: Would download all datasets")
            manager.list_datasets()

        elif args.model:
            print(f"Demo: Would download model '{args.model}'")
            if args.model in manager.models:
                print(f"Model info: {manager.models[args.model]['description']}")
            else:
                print(f"Unknown model. Available: {', '.join(manager.models.keys())}")
                success = False

        elif args.dataset:
            print(f"Demo: Would download dataset '{args.dataset}'")
            if args.dataset in manager.datasets:
                print(f"Dataset info: {manager.datasets[args.dataset]['description']}")
            else:
                print(f"Unknown dataset. Available: {', '.join(manager.datasets.keys())}")
                success = False

        else:
            print("No action specified. Use --help for options.")
            print("\nQuick start:")
            print("  python use_case_3_download_models.py --list_models")
            print("  python use_case_3_download_models.py --list_datasets")
            print("  python use_case_3_download_models.py --create_samples")
            return 1

        return 0 if success else 1

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)