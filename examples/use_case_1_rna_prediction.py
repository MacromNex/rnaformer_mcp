#!/usr/bin/env python3
"""
RNAformer Use Case 1: Single RNA Sequence Secondary Structure Prediction

This script demonstrates how to predict the secondary structure of a single RNA sequence
using a pre-trained RNAformer model.

Usage:
    python use_case_1_rna_prediction.py --sequence "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA" \
                                        --state_dict examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth \
                                        --config examples/models/RNAformer_32M_config_intra_family_finetuned.yml

Default example:
    python use_case_1_rna_prediction.py  # Uses default tRNA sequence and model
"""

import argparse
import os
import sys
import json
from pathlib import Path

# Add the scripts directory to Python path for the shared runtime
scripts_path = Path(__file__).parent.parent / "scripts"
repo_path = Path(__file__).parent.parent / "repo" / "RNAformer"
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(scripts_path))
sys.path.insert(0, str(repo_path))
sys.path.insert(0, str(src_path))

try:
    from path_policy import resolve_output_path
    import rnaformer_runtime
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)


def predict_rna_structure(sequence, model_path, config_path, cycling=0, device='auto'):
    """
    Predict RNA secondary structure using RNAformer.

    Args:
        sequence (str): RNA sequence (A, C, G, U)
        model_path (str): Path to model state dict (.pth file)
        config_path (str): Path to model config (.yml file)
        cycling (int): Number of recycling steps for iterative refinement
        device (str): Device to run on ('cpu', 'cuda', 'auto')

    Returns:
        dict: Prediction results with base pair indices and confidence scores
    """

    # Determine device
    device = rnaformer_runtime.resolve_device(device)

    print(f"Using device: {device}")
    print(f"Input sequence length: {len(sequence)}")
    print(f"Cycling steps: {cycling}")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model, config, device = rnaformer_runtime.load_model(
        config_path,
        model_path,
        device=device,
        cycling_steps=cycling,
    )
    results = rnaformer_runtime.predict_structure(
        model,
        config,
        sequence,
        device=device,
        confidence_threshold=0.5,
        cycling_steps=cycling,
    )
    results.update({
        'model_path': model_path,
        'config_path': config_path,
    })
    return results


def format_output(results):
    """Format prediction results for display."""

    print("=" * 60)
    print("RNAformer Secondary Structure Prediction Results")
    print("=" * 60)

    print(f"Sequence: {results['sequence']}")
    print(f"Length: {results['sequence_length']} nucleotides")
    print(f"Model: {os.path.basename(results['model_path'])}")
    print(f"Cycling steps: {results['cycling_steps']}")
    print(f"Device: {results['device']}")
    print()

    print(f"Predicted base pairs: {len(results['base_pairs'])}")
    print()

    if results['base_pairs']:
        print("Base pairs (sorted by confidence):")
        print("Position 1 | Position 2 | Confidence | Base Pair")
        print("-" * 50)

        for i, ((pos1, pos2), confidence) in enumerate(zip(results['base_pairs'][:20], results['confidence_scores'][:20])):
            base1 = results['sequence'][pos1]
            base2 = results['sequence'][pos2]
            print(f"{pos1:9d} | {pos2:9d} | {confidence:10.4f} | {base1}-{base2}")

            if i == 19 and len(results['base_pairs']) > 20:
                print(f"... and {len(results['base_pairs']) - 20} more pairs")
                break
    else:
        print("No base pairs predicted.")

    print("\nNote: Positions are 0-indexed (first nucleotide is position 0)")


def save_results(results, output_file):
    """Save prediction results to JSON file."""

    output_path = resolve_output_path(output_file)

    # Convert numpy types to Python types for JSON serialization
    json_results = {
        'sequence': results['sequence'],
        'sequence_length': results['sequence_length'],
        'base_pairs': [(int(i), int(j)) for i, j in results['base_pairs']],
        'confidence_scores': [float(score) for score in results['confidence_scores']],
        'matrix_pairs': [(int(i), int(j)) for i, j in results['matrix_pairs']],
        'matrix_confidence_scores': [
            float(score) for score in results['matrix_confidence_scores']
        ],
        'raw_total_pairs': results['raw_total_pairs'],
        'decode_strategy': results['decode_strategy'],
        'cycling_applied': results['cycling_applied'],
        'cycling_steps': results['cycling_steps'],
        'device': results['device'],
        'model_path': results['model_path'],
        'config_path': results['config_path']
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="RNAformer RNA Secondary Structure Prediction")

    # Default tRNA sequence for testing
    default_sequence = "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"

    parser.add_argument(
        "--sequence", "-s",
        type=str,
        default=default_sequence,
        help="RNA sequence to predict (A, C, G, U). Default: tRNA example"
    )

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
        help="Number of recycling steps for iterative refinement (default: 6)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on (default: auto)"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file to save results (JSON format)"
    )

    args = parser.parse_args()

    try:
        # Check if model files exist
        if not os.path.exists(args.state_dict):
            print(f"Error: Model file not found: {args.state_dict}")
            print("\nTo download models, run:")
            print("bash repo/RNAformer/download_all_models.sh")
            return 1

        if not os.path.exists(args.config):
            print(f"Error: Config file not found: {args.config}")
            print("\nTo download models and configs, run:")
            print("bash repo/RNAformer/download_all_models.sh")
            return 1

        # Validate sequence
        valid_chars = set('ACGUN')  # Allow N for unknown
        if not all(c.upper() in valid_chars for c in args.sequence):
            print("Error: Invalid characters in sequence. Only A, C, G, U, N are allowed.")
            return 1

        # Run prediction
        results = predict_rna_structure(
            sequence=args.sequence.upper(),
            model_path=args.state_dict,
            config_path=args.config,
            cycling=args.cycling,
            device=args.device
        )

        # Display results
        format_output(results)

        # Save results if requested
        if args.output:
            save_results(results, args.output)

        return 0

    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
