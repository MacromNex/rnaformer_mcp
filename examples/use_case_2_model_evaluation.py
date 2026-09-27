#!/usr/bin/env python3
"""
RNAformer Use Case 2: Model Evaluation on Test Datasets

This script demonstrates how to evaluate RNAformer models on benchmark datasets
and compute comprehensive metrics.

Usage:
    python use_case_2_model_evaluation.py --state_dict examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth \
                                          --config examples/models/RNAformer_32M_config_intra_family_finetuned.yml

Specific datasets:
    python use_case_2_model_evaluation.py --eval_synthetic  # Synthetic test set only
    python use_case_2_model_evaluation.py --eval_bprna     # BPRNA test set only
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Add the repo to Python path for imports
repo_path = Path(__file__).parent.parent / "repo" / "RNAformer"
sys.path.insert(0, str(repo_path))

try:
    import torch
    import yaml
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from RNAformer.utils.configuration import Config
    from RNAformer.model.RNAformer import RiboFormer
    from RNAformer.utils.eval_predictions import evaluate
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)


def sequence2index_vector(seq):
    """Convert RNA sequence to numerical tensor."""
    seq = seq.upper().replace('T', 'U')
    mapping = {'A': 0, 'C': 1, 'G': 2, 'U': 3, 'N': 4}
    indices = [mapping.get(char, 4) for char in seq]
    return torch.tensor(indices, dtype=torch.long)


def insert_lora_layer(model, config):
    """Insert LoRA layers if configured."""
    try:
        import loralib as lora
        if hasattr(config, 'lora') and getattr(config.lora, 'enable', False):
            print("LoRA layers enabled but insertion not implemented in this example")
    except ImportError:
        pass
    return model


def load_test_datasets(data_dir="data"):
    """
    Load test datasets. In a real implementation, this would download
    and load the actual test data.
    """
    print("Loading test datasets...")

    # Example datasets that would be loaded
    datasets = {
        'pdb_ts1': [],
        'pdb_ts2': [],
        'pdb_ts3': [],
        'pdb_ts_hard': [],
        'synthetic_test': [],
        'bprna_ts0': []
    }

    # For demo purposes, create some example data
    # In real implementation, this would load from pickle files
    example_sequences = [
        "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA",
        "GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA",
        "CGCCAGGAUAAGCCUGGCGCGGUCCGCGGCGCCGUUGACUUGUGUGUGUUGGGGCAGA",
        "AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC",
        "UGAGAGCCUAGAGCGCGGGCGCGGGCGCGGUCGGGUUCGGGCGCGGGCGCGCUCUGGCGCGGGCGCGGGCG"
    ]

    for dataset_name in datasets:
        if dataset_name == 'synthetic_test':
            # Create synthetic test data
            datasets[dataset_name] = [
                {
                    'sequence': seq,
                    'structure_matrix': np.random.randint(0, 2, (len(seq), len(seq))),  # Random for demo
                    'id': f'synthetic_{i}',
                    'length': len(seq)
                }
                for i, seq in enumerate(example_sequences)
            ]
        elif dataset_name == 'bprna_ts0':
            # Create BPRNA test data
            datasets[dataset_name] = [
                {
                    'sequence': seq,
                    'structure_matrix': np.random.randint(0, 2, (len(seq), len(seq))),  # Random for demo
                    'id': f'bprna_{i}',
                    'length': len(seq)
                }
                for i, seq in enumerate(example_sequences[:3])
            ]
        else:
            # PDB test sets
            datasets[dataset_name] = [
                {
                    'sequence': seq,
                    'structure_matrix': np.random.randint(0, 2, (len(seq), len(seq))),  # Random for demo
                    'id': f'{dataset_name}_{i}',
                    'length': len(seq)
                }
                for i, seq in enumerate(example_sequences[:2])
            ]

    print(f"Loaded datasets:")
    for name, data in datasets.items():
        print(f"  {name}: {len(data)} samples")

    return datasets


def evaluate_on_dataset(model, config, dataset, dataset_name, device, cycling=0):
    """
    Evaluate model on a single dataset.

    Returns:
        dict: Evaluation metrics and predictions
    """
    print(f"\nEvaluating on {dataset_name} ({len(dataset)} samples)...")

    all_predictions = []
    all_targets = []
    all_confidences = []
    sample_results = []

    model.eval()
    with torch.no_grad():
        for sample in tqdm(dataset, desc=f"Processing {dataset_name}"):
            try:
                sequence = sample['sequence']
                target_matrix = sample['structure_matrix']

                # Prepare input
                seq_tensor = sequence2index_vector(sequence).unsqueeze(0).to(device)
                seq_len = torch.tensor([len(sequence)], dtype=torch.long).to(device)
                pdb_sample = torch.tensor([1.0], dtype=torch.float).to(device)

                # Model inference
                logits, pair_mask = model(seq_tensor, seq_len, pdb_sample, max_cycle=cycling)

                # Get probabilities and predictions
                probs = torch.sigmoid(logits)
                predictions = (probs > 0.5).cpu().numpy()[0]

                # Store results
                all_predictions.append(predictions)
                all_targets.append(target_matrix)
                all_confidences.append(probs.cpu().numpy()[0])

                # Calculate per-sample metrics
                sample_metrics = calculate_sample_metrics(predictions, target_matrix)
                sample_results.append({
                    'id': sample['id'],
                    'length': len(sequence),
                    'metrics': sample_metrics
                })

            except Exception as e:
                print(f"Error processing sample {sample.get('id', 'unknown')}: {e}")
                continue

    # Calculate overall metrics
    if all_predictions:
        overall_metrics = calculate_overall_metrics(all_predictions, all_targets)
    else:
        overall_metrics = {}

    return {
        'dataset_name': dataset_name,
        'num_samples': len(dataset),
        'processed_samples': len(all_predictions),
        'overall_metrics': overall_metrics,
        'sample_results': sample_results,
        'cycling_steps': cycling
    }


def calculate_sample_metrics(predictions, target):
    """Calculate metrics for a single sample."""
    # Ensure matrices are symmetric and upper triangular
    pred_triu = np.triu(predictions, k=1)
    target_triu = np.triu(target, k=1)

    # Flatten for metric calculation
    pred_flat = pred_triu.flatten()
    target_flat = target_triu.flatten()

    # Calculate confusion matrix components
    tp = np.sum((pred_flat == 1) & (target_flat == 1))
    tn = np.sum((pred_flat == 0) & (target_flat == 0))
    fp = np.sum((pred_flat == 1) & (target_flat == 0))
    fn = np.sum((pred_flat == 0) & (target_flat == 1))

    # Calculate metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Matthews Correlation Coefficient
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    # Solved rate (perfect prediction)
    solved = 1.0 if np.array_equal(pred_flat, target_flat) else 0.0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mcc': mcc,
        'solved': solved,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


def calculate_overall_metrics(all_predictions, all_targets):
    """Calculate aggregated metrics across all samples."""
    # Aggregate confusion matrix components
    total_tp = total_tn = total_fp = total_fn = 0
    total_solved = 0

    for pred, target in zip(all_predictions, all_targets):
        pred_triu = np.triu(pred, k=1).flatten()
        target_triu = np.triu(target, k=1).flatten()

        tp = np.sum((pred_triu == 1) & (target_triu == 1))
        tn = np.sum((pred_triu == 0) & (target_triu == 0))
        fp = np.sum((pred_triu == 1) & (target_triu == 0))
        fn = np.sum((pred_triu == 0) & (target_triu == 1))

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

        if np.array_equal(pred_triu, target_triu):
            total_solved += 1

    # Calculate overall metrics
    total_samples = len(all_predictions)
    total_predictions = total_tp + total_tn + total_fp + total_fn

    accuracy = (total_tp + total_tn) / total_predictions if total_predictions > 0 else 0.0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    denom = np.sqrt((total_tp + total_fp) * (total_tp + total_fn) * (total_tn + total_fp) * (total_tn + total_fn))
    mcc = (total_tp * total_tn - total_fp * total_fn) / denom if denom > 0 else 0.0

    solved_rate = total_solved / total_samples if total_samples > 0 else 0.0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mcc': mcc,
        'solved_rate': solved_rate,
        'total_tp': int(total_tp),
        'total_tn': int(total_tn),
        'total_fp': int(total_fp),
        'total_fn': int(total_fn),
        'total_samples': total_samples
    }


def run_evaluation(model_path, config_path, eval_synthetic=False, eval_bprna=False,
                  cycling=0, device='auto', save_predictions=False):
    """
    Run comprehensive evaluation on test datasets.

    Args:
        model_path: Path to model weights
        config_path: Path to model config
        eval_synthetic: Only evaluate on synthetic test set
        eval_bprna: Only evaluate on BPRNA test set
        cycling: Number of recycling steps
        device: Device to run on
        save_predictions: Whether to save detailed predictions

    Returns:
        dict: Complete evaluation results
    """

    # Setup device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Running RNAformer evaluation on {device}")
    print(f"Model: {os.path.basename(model_path)}")
    print(f"Cycling: {cycling} steps")

    # Load model
    print("Loading model...")
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    config = Config(config_dict)

    model = RiboFormer(config)
    model = insert_lora_layer(model, config)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)

    # Load test datasets
    datasets = load_test_datasets()

    # Determine which datasets to evaluate
    if eval_synthetic:
        selected_datasets = {'synthetic_test': datasets['synthetic_test']}
    elif eval_bprna:
        selected_datasets = {'bprna_ts0': datasets['bprna_ts0']}
    else:
        # Evaluate on all PDB test sets
        selected_datasets = {
            'pdb_ts1': datasets['pdb_ts1'],
            'pdb_ts2': datasets['pdb_ts2'],
            'pdb_ts3': datasets['pdb_ts3'],
            'pdb_ts_hard': datasets['pdb_ts_hard']
        }

    # Run evaluation
    evaluation_results = {}
    start_time = time.time()

    for dataset_name, dataset in selected_datasets.items():
        if len(dataset) == 0:
            print(f"Skipping empty dataset: {dataset_name}")
            continue

        result = evaluate_on_dataset(
            model, config, dataset, dataset_name, device, cycling
        )
        evaluation_results[dataset_name] = result

    total_time = time.time() - start_time

    # Compile summary
    summary = {
        'model_path': model_path,
        'config_path': config_path,
        'cycling_steps': cycling,
        'device': device,
        'evaluation_time_seconds': total_time,
        'dataset_results': evaluation_results
    }

    return summary


def format_evaluation_results(results):
    """Format and display evaluation results."""

    print("\n" + "=" * 80)
    print("RNAformer Model Evaluation Results")
    print("=" * 80)

    print(f"Model: {os.path.basename(results['model_path'])}")
    print(f"Device: {results['device']}")
    print(f"Cycling: {results['cycling_steps']} steps")
    print(f"Evaluation time: {results['evaluation_time_seconds']:.2f} seconds")
    print()

    # Summary table
    print("Dataset Summary:")
    print("-" * 80)
    print(f"{'Dataset':<15} {'Samples':<8} {'F1':<8} {'MCC':<8} {'Precision':<10} {'Recall':<8} {'Solved%':<8}")
    print("-" * 80)

    for dataset_name, dataset_result in results['dataset_results'].items():
        metrics = dataset_result['overall_metrics']
        print(f"{dataset_name:<15} {dataset_result['processed_samples']:<8} "
              f"{metrics.get('f1_score', 0):<8.3f} {metrics.get('mcc', 0):<8.3f} "
              f"{metrics.get('precision', 0):<10.3f} {metrics.get('recall', 0):<8.3f} "
              f"{metrics.get('solved_rate', 0)*100:<8.1f}")

    print("-" * 80)

    # Detailed results for each dataset
    for dataset_name, dataset_result in results['dataset_results'].items():
        print(f"\nDetailed Results - {dataset_name}:")
        print("-" * 50)

        metrics = dataset_result['overall_metrics']
        print(f"Samples processed: {dataset_result['processed_samples']}/{dataset_result['num_samples']}")
        print(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
        print(f"Precision: {metrics.get('precision', 0):.4f}")
        print(f"Recall: {metrics.get('recall', 0):.4f}")
        print(f"F1-score: {metrics.get('f1_score', 0):.4f}")
        print(f"MCC: {metrics.get('mcc', 0):.4f}")
        print(f"Solved rate: {metrics.get('solved_rate', 0)*100:.2f}%")
        print(f"Confusion matrix: TP={metrics.get('total_tp', 0)}, "
              f"TN={metrics.get('total_tn', 0)}, "
              f"FP={metrics.get('total_fp', 0)}, "
              f"FN={metrics.get('total_fn', 0)}")


def save_evaluation_results(results, output_file):
    """Save evaluation results to JSON file."""

    # Make results JSON serializable
    json_results = {
        'model_path': results['model_path'],
        'config_path': results['config_path'],
        'cycling_steps': results['cycling_steps'],
        'device': results['device'],
        'evaluation_time_seconds': results['evaluation_time_seconds'],
        'dataset_results': {}
    }

    for dataset_name, dataset_result in results['dataset_results'].items():
        json_results['dataset_results'][dataset_name] = {
            'dataset_name': dataset_result['dataset_name'],
            'num_samples': dataset_result['num_samples'],
            'processed_samples': dataset_result['processed_samples'],
            'cycling_steps': dataset_result['cycling_steps'],
            'overall_metrics': dataset_result['overall_metrics'],
            # Don't save sample_results to keep file size reasonable
        }

    with open(output_file, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nEvaluation results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="RNAformer Model Evaluation")

    parser.add_argument(
        "--state_dict",
        type=str,
        default="examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
        help="Path to model state dict (.pth file)"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
        help="Path to model config (.yml file)"
    )

    parser.add_argument(
        "--cycling", "-c",
        type=int,
        default=6,
        help="Number of recycling steps (default: 6)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on (default: auto)"
    )

    parser.add_argument(
        "--eval_synthetic", "-y",
        action="store_true",
        help="Evaluate on synthetic test set only"
    )

    parser.add_argument(
        "--eval_bprna", "-b",
        action="store_true",
        help="Evaluate on BPRNA test set only"
    )

    parser.add_argument(
        "--save_predictions", "-s",
        action="store_true",
        help="Save detailed prediction results"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file to save evaluation results (JSON format)"
    )

    args = parser.parse_args()

    try:
        # Check if model files exist
        if not os.path.exists(args.state_dict):
            print(f"Error: Model file not found: {args.state_dict}")
            print("To download models, run: bash repo/RNAformer/download_all_models.sh")
            return 1

        if not os.path.exists(args.config):
            print(f"Error: Config file not found: {args.config}")
            print("To download models, run: bash repo/RNAformer/download_all_models.sh")
            return 1

        # Run evaluation
        results = run_evaluation(
            model_path=args.state_dict,
            config_path=args.config,
            eval_synthetic=args.eval_synthetic,
            eval_bprna=args.eval_bprna,
            cycling=args.cycling,
            device=args.device,
            save_predictions=args.save_predictions
        )

        # Display results
        format_evaluation_results(results)

        # Save results if requested
        if args.output:
            save_evaluation_results(results, args.output)

        return 0

    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)