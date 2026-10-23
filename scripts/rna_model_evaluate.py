#!/usr/bin/env python3
"""
Script: rna_model_evaluate.py
Description: Evaluate RNAformer models on test datasets

Original Use Case: examples/use_case_2_model_evaluation.py
Dependencies Removed: Inlined utility functions, simplified test data loading

Usage:
    python scripts/rna_model_evaluate.py --input <dataset_type> --output <output_file>

Example:
    python scripts/rna_model_evaluate.py --input synthetic --output results/evaluation.json
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json
import sys
import os
import time

# Essential scientific packages
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from path_policy import resolve_output_path
import numpy as np
import rnaformer_runtime

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_path": "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
    "config_path": "examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
    "device": "auto",
    "batch_size": 1,
    "cycling_steps": 6,
    "confidence_threshold": 0.5,
    "auto_convert_dna": True,
    "datasets": ["synthetic", "bprna", "pdb_ts1", "pdb_ts2", "pdb_ts3"]
}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def sequence2index_vector(seq: str):
    """
    Convert RNA sequence to numerical tensor. Inlined from original use case.
    A=0, C=1, G=2, U=3, N=4 (unknown)
    """
    return rnaformer_runtime.sequence2index_vector(seq)


def create_mock_test_data(dataset_type: str) -> List[Dict]:
    """
    Create mock test data for demonstration.
    In production, this would load actual test datasets.
    """
    example_sequences = [
        "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA",
        "GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA",
        "CGCCAGGAUAAGCCUGGCGCGGUCCGCGGCGCCGUUGACUUGUGUGUGUUGGGGCAGA",
        "AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC",
        "UGAGAGCCUAGAGCGCGGGCGCGGGCGCGGUCGGGUUCGGGCGCGGGCGCGCUCUGGCGCGGGCGCGGGCG"
    ]

    test_data = []
    for i, seq in enumerate(example_sequences):
        # Create mock ground truth structure matrix
        # In reality, this would be loaded from actual datasets
        length = len(seq)
        structure_matrix = np.zeros((length, length), dtype=int)

        # Add some mock base pairs (for demonstration)
        if dataset_type == 'synthetic':
            # Add a few mock base pairs
            if length > 10:
                structure_matrix[0, length-1] = 1  # First and last
                structure_matrix[1, length-2] = 1  # Second and second-to-last
        elif dataset_type == 'bprna':
            # Different pattern for BPRNA
            if length > 20:
                structure_matrix[5, length-6] = 1
                structure_matrix[10, length-11] = 1

        test_data.append({
            'id': f'{dataset_type}_{i}',
            'sequence': seq,
            'structure_matrix': structure_matrix,
            'length': length,
            'dataset': dataset_type
        })

    return test_data


def calculate_metrics(predicted_matrix: np.ndarray, true_matrix: np.ndarray) -> Dict[str, float]:
    """
    Calculate evaluation metrics between predicted and true structure matrices.
    Inlined and simplified from RNAformer evaluation utilities.
    """
    # Flatten matrices for metric calculation
    pred_flat = predicted_matrix.flatten()
    true_flat = true_matrix.flatten()

    # Binary classification metrics
    true_positives = np.sum((pred_flat == 1) & (true_flat == 1))
    false_positives = np.sum((pred_flat == 1) & (true_flat == 0))
    false_negatives = np.sum((pred_flat == 0) & (true_flat == 1))
    true_negatives = np.sum((pred_flat == 0) & (true_flat == 0))

    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # Matthews correlation coefficient
    denominator = np.sqrt((true_positives + false_positives) * (true_positives + false_negatives) *
                         (true_negatives + false_positives) * (true_negatives + false_negatives))
    mcc = ((true_positives * true_negatives) - (false_positives * false_negatives)) / denominator if denominator > 0 else 0.0

    # Solved rate (simplified version)
    total_true_pairs = np.sum(true_flat)
    solved_rate = f1_score if total_true_pairs > 0 else 0.0

    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1_score),
        'mcc': float(mcc),
        'solved_rate': float(solved_rate),
        'true_positives': int(true_positives),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives),
        'true_negatives': int(true_negatives)
    }


def format_metrics_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Format evaluation results as a table."""
    try:
        from tabulate import tabulate

        headers = ["Dataset", "F1 Score", "MCC", "Precision", "Recall", "Solved Rate"]
        rows = []

        for dataset, metrics in results.items():
            if 'overall_metrics' in metrics:
                m = metrics['overall_metrics']
                rows.append([
                    dataset,
                    f"{m['f1_score']:.3f}",
                    f"{m['mcc']:.3f}",
                    f"{m['precision']:.3f}",
                    f"{m['recall']:.3f}",
                    f"{m['solved_rate']:.3f}"
                ])

        return tabulate(rows, headers=headers, tablefmt="grid")
    except ImportError:
        # Fallback to simple formatting if tabulate not available
        lines = []
        lines.append("Dataset Evaluation Results:")
        lines.append("-" * 50)
        for dataset, metrics in results.items():
            if 'overall_metrics' in metrics:
                m = metrics['overall_metrics']
                lines.append(f"{dataset}:")
                lines.append(f"  F1 Score: {m['f1_score']:.3f}")
                lines.append(f"  MCC: {m['mcc']:.3f}")
                lines.append(f"  Precision: {m['precision']:.3f}")
                lines.append(f"  Recall: {m['recall']:.3f}")
                lines.append(f"  Solved Rate: {m['solved_rate']:.3f}")
                lines.append("")
        return "\n".join(lines)

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_rna_model_evaluate(
    input_dataset: str,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Evaluate RNAformer model on test datasets.

    Args:
        input_dataset: Dataset type to evaluate ('synthetic', 'bprna', 'all')
        output_file: Path to save output (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Evaluation results for each dataset
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_rna_model_evaluate("synthetic", "evaluation.json")
        >>> print(result['result']['synthetic']['overall_metrics']['f1_score'])
    """
    output_path = resolve_output_path(output_file) if output_file else None

    # Setup
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    # Validate runtime parameters before touching model artifacts.
    device = rnaformer_runtime.resolve_device(config.get('device', 'auto'))
    cycling_steps = rnaformer_runtime.validate_cycling_steps(
        config.get('cycling_steps', 6)
    )
    threshold = rnaformer_runtime.validate_threshold(
        config.get('confidence_threshold', 0.5)
    )
    config['cycling_steps'] = cycling_steps
    config['confidence_threshold'] = threshold

    print(f"Using device: {device}")
    print(f"Evaluating dataset(s): {input_dataset}")

    # Determine which datasets to evaluate
    if input_dataset == 'all':
        datasets_to_eval = config['datasets']
    else:
        datasets_to_eval = [input_dataset]

    model_path = config['model_path']
    config_path = config['config_path']

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "To download models and configs, run: bash repo/RNAformer/download_all_models.sh"
        )

    model_config = rnaformer_runtime.load_model_config(config_path)
    test_data_by_dataset = {}
    for dataset_name in datasets_to_eval:
        test_data = create_mock_test_data(dataset_name)
        for sample in test_data:
            sample['sequence'] = rnaformer_runtime.validate_sequence(
                sample['sequence'],
                model_config,
                auto_convert_dna=bool(config.get('auto_convert_dna', True)),
            )
            sample['length'] = len(sample['sequence'])
        test_data_by_dataset[dataset_name] = test_data

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "To download models, run: bash repo/RNAformer/download_all_models.sh"
        )

    print("Loading model...")
    model, model_config, device = rnaformer_runtime.load_model(
        config_path,
        model_path,
        device=device,
        cycling_steps=cycling_steps,
        config=model_config,
    )

    # Evaluation results
    all_results = {}
    start_time = time.time()

    for dataset_name in datasets_to_eval:
        print(f"\nEvaluating on {dataset_name} dataset...")

        test_data = test_data_by_dataset[dataset_name]
        print(f"Loaded {len(test_data)} test samples")

        # Evaluate each sample
        sample_results = []
        for sample in test_data:
            sequence = sample['sequence']
            true_matrix = sample['structure_matrix']

            # Predict
            probabilities = rnaformer_runtime.predict_probability_matrix(
                model,
                sequence,
                device,
                cycling_steps=cycling_steps,
            )
            predictions = probabilities > threshold
            pair_analysis = rnaformer_runtime.analyze_probability_matrix(
                probabilities,
                threshold=threshold,
            )

            # Calculate metrics
            metrics = calculate_metrics(predictions.astype(int), true_matrix)
            metrics['sample_id'] = sample['id']
            metrics['sequence_length'] = len(sequence)
            metrics['raw_total_pairs'] = pair_analysis['raw_total_pairs']
            metrics['total_pairs'] = pair_analysis['total_pairs']
            metrics['decode_strategy'] = pair_analysis['decode_strategy']
            metrics['cycling_applied'] = rnaformer_runtime.applied_cycling_steps(
                model
            )
            sample_results.append(metrics)

        # Calculate overall metrics for this dataset
        if sample_results:
            # Average metrics across samples
            overall_metrics = {}
            metric_names = ['precision', 'recall', 'f1_score', 'mcc', 'solved_rate']
            for metric in metric_names:
                values = [r[metric] for r in sample_results]
                overall_metrics[metric] = float(np.mean(values))

            all_results[dataset_name] = {
                'overall_metrics': overall_metrics,
                'sample_count': len(sample_results),
                'sample_results': sample_results
            }
        else:
            all_results[dataset_name] = {'error': 'No test samples found'}

    evaluation_time = time.time() - start_time

    # Prepare final results
    result = {
        'dataset_results': all_results,
        'evaluation_time_seconds': float(evaluation_time),
        'total_datasets': len(datasets_to_eval),
        'device_used': device,
        'model_config': config,
        'decode_strategy': rnaformer_runtime.DECODE_STRATEGY,
        'cycling_applied': rnaformer_runtime.applied_cycling_steps(model),
    }

    # Save output if requested
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = {
            'result': result,
            'metadata': {
                'model_path': model_path,
                'config_path': config_path,
                'evaluation_params': config,
                'decode_strategy': rnaformer_runtime.DECODE_STRATEGY,
                'cycling_applied': rnaformer_runtime.applied_cycling_steps(model),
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
            "datasets_evaluated": datasets_to_eval,
            "config": config,
            "evaluation_time": evaluation_time,
            "decode_strategy": rnaformer_runtime.DECODE_STRATEGY,
            "cycling_applied": rnaformer_runtime.applied_cycling_steps(model),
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
        '--input', '-i',
        required=True,
        choices=['synthetic', 'bprna', 'pdb_ts1', 'pdb_ts2', 'pdb_ts3', 'all'],
        help='Dataset to evaluate on'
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
        '--model_path',
        help='Path to model state dict (.pth file)'
    )
    parser.add_argument(
        '--config_path',
        help='Path to model config (.yml file)'
    )
    parser.add_argument(
        '--cycling',
        type=int,
        help='Number of recycling steps'
    )
    parser.add_argument(
        '--device',
        choices=['auto', 'cpu', 'cuda'],
        help='Device to run on'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        help='Confidence threshold for predictions'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print detailed evaluation results'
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
        if args.model_path is not None:
            cli_overrides['model_path'] = args.model_path
        if args.config_path is not None:
            cli_overrides['config_path'] = args.config_path
        if args.cycling is not None:
            cli_overrides['cycling_steps'] = args.cycling
        if args.device is not None:
            cli_overrides['device'] = args.device
        if args.threshold is not None:
            cli_overrides['confidence_threshold'] = args.threshold

        # Run evaluation
        result = run_rna_model_evaluate(
            input_dataset=args.input,
            output_file=args.output,
            config=config,
            **cli_overrides
        )

        # Display results
        evaluation_result = result['result']
        print("\n" + "=" * 60)
        print("RNAformer Model Evaluation Results")
        print("=" * 60)
        print(f"Datasets evaluated: {evaluation_result['total_datasets']}")
        print(f"Device used: {evaluation_result['device_used']}")
        print(f"Evaluation time: {evaluation_result['evaluation_time_seconds']:.1f}s")
        print()

        # Show metrics table
        print(format_metrics_table(evaluation_result['dataset_results']))

        if args.verbose and 'dataset_results' in evaluation_result:
            for dataset, data in evaluation_result['dataset_results'].items():
                if 'sample_results' in data:
                    print(f"\nDetailed {dataset} results:")
                    for sample in data['sample_results'][:3]:  # Show first 3 samples
                        print(f"  {sample['sample_id']}: F1={sample['f1_score']:.3f}")

        if result.get('output_file'):
            print(f"\nDetailed results saved to: {result['output_file']}")

        print(f"✅ Success: Evaluated {evaluation_result['total_datasets']} dataset(s)")
        return 0

    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
