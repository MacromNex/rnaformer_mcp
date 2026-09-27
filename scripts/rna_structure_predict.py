#!/usr/bin/env python3
"""
Script: rna_structure_predict.py
Description: Predict RNA secondary structure using RNAformer

Original Use Case: examples/use_case_1_rna_prediction.py
Dependencies Removed: Inlined sequence2index_vector function

Usage:
    python scripts/rna_structure_predict.py --input <sequence_string> --output <output_file>

Example:
    python scripts/rna_structure_predict.py --input "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA" --output results/prediction.json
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

# Essential scientific packages
import numpy as np
import torch
import yaml

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_path": "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
    "config_path": "examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
    "cycling_steps": 6,
    "device": "auto",
    "confidence_threshold": 0.5,
    "default_sequence": "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"
}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def sequence2index_vector(seq: str) -> torch.Tensor:
    """
    Convert RNA sequence to numerical tensor. Inlined from original use case.
    A=0, C=1, G=2, U=3, N=4 (unknown)
    """
    seq = seq.upper().replace('T', 'U')  # Convert DNA to RNA
    mapping = {'A': 0, 'C': 1, 'G': 2, 'U': 3, 'N': 4}

    indices = []
    for char in seq:
        indices.append(mapping.get(char, 4))  # Default to N=4 for unknown characters

    return torch.tensor(indices, dtype=torch.long)


def validate_rna_sequence(sequence: str) -> bool:
    """Validate RNA sequence contains only valid characters."""
    valid_chars = set('ACGUN')  # Allow N for unknown
    return all(c.upper() in valid_chars for c in sequence)


def format_base_pairs(base_pairs: List[Tuple[int, int]], confidences: List[float], sequence: str, max_pairs: int = 20) -> str:
    """Format base pairs for display."""
    if not base_pairs:
        return "No base pairs predicted."

    output = []
    output.append("Base pairs (sorted by confidence):")
    output.append("Position 1 | Position 2 | Confidence | Base Pair")
    output.append("-" * 50)

    for i, ((pos1, pos2), confidence) in enumerate(zip(base_pairs[:max_pairs], confidences[:max_pairs])):
        base1 = sequence[pos1]
        base2 = sequence[pos2]
        output.append(f"{pos1:9d} | {pos2:9d} | {confidence:10.4f} | {base1}-{base2}")

        if i == max_pairs - 1 and len(base_pairs) > max_pairs:
            output.append(f"... and {len(base_pairs) - max_pairs} more pairs")
            break

    return "\n".join(output)

# ==============================================================================
# Lazy Loading for Repo Dependencies
# ==============================================================================
def get_repo_models():
    """Lazy load RNAformer models to minimize startup time."""
    # Add the repo to Python path for imports
    script_dir = Path(__file__).parent
    repo_path = script_dir.parent / "repo" / "RNAformer"

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from RNAformer.utils.configuration import Config
        from RNAformer.model.RNAformer import RiboFormer
        return Config, RiboFormer
    except ImportError as e:
        raise ImportError(f"Could not import RNAformer modules: {e}. Please ensure the repo is available at {repo_path}")


def insert_lora_layer(model, config):
    """Insert LoRA (Low-Rank Adaptation) layers for fine-tuning if configured."""
    try:
        import loralib as lora
        if hasattr(config, 'lora') and getattr(config.lora, 'enable', False):
            print("LoRA layers enabled in config, but insertion not implemented in this example")
    except ImportError:
        pass  # LoRA library not available, continue without

    return model

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_rna_structure_predict(
    input_sequence: str,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Predict RNA secondary structure using RNAformer.

    Args:
        input_sequence: RNA sequence (A, C, G, U, N allowed)
        output_file: Path to save output (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Prediction results with base pairs and confidences
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_rna_structure_predict("GCCCGCAU", "output.json")
        >>> print(result['result']['base_pairs'])
    """
    # Setup
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    # Validate input sequence
    if not validate_rna_sequence(input_sequence):
        raise ValueError("Invalid characters in sequence. Only A, C, G, U, N are allowed.")

    if len(input_sequence) == 0:
        raise ValueError("Empty sequence provided.")

    # Determine device
    device = config.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {device}")
    print(f"Input sequence length: {len(input_sequence)}")
    print(f"Cycling steps: {config.get('cycling_steps', 6)}")

    # Check model files exist
    model_path = config['model_path']
    config_path = config['config_path']

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "To download models, run: bash repo/RNAformer/download_all_models.sh"
        )

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "To download models and configs, run: bash repo/RNAformer/download_all_models.sh"
        )

    # Lazy load repo dependencies
    Config, RiboFormer = get_repo_models()

    # Load configuration
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    model_config = Config(config_dict)

    # Load model
    model = RiboFormer(model_config)
    model = insert_lora_layer(model, model_config)

    # Load state dict
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Prepare input
    sequence_tensor = sequence2index_vector(input_sequence).unsqueeze(0).to(device)  # Add batch dimension
    seq_len = torch.tensor([len(input_sequence)], dtype=torch.long).to(device)
    pdb_sample = torch.tensor([1.0], dtype=torch.float).to(device)  # Indicating this is experimental data

    # Prediction
    with torch.no_grad():
        logits, pair_mask = model(sequence_tensor, seq_len, pdb_sample,
                                max_cycle=config.get('cycling_steps', 6))

        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(logits)

        # Get predictions (threshold at config value)
        threshold = config.get('confidence_threshold', 0.5)
        predictions = (probs > threshold).cpu().numpy()[0]  # Remove batch dimension
        confidence_scores = probs.cpu().numpy()[0]

    # Extract base pairs
    base_pairs = []
    confidence_pairs = []

    for i in range(len(input_sequence)):
        for j in range(i + 1, len(input_sequence)):
            if predictions[i, j]:
                base_pairs.append((i, j))
                confidence_pairs.append(confidence_scores[i, j])

    # Sort by confidence
    paired_data = list(zip(base_pairs, confidence_pairs))
    paired_data.sort(key=lambda x: x[1], reverse=True)

    base_pairs_sorted = [pair[0] for pair in paired_data]
    confidences_sorted = [pair[1] for pair in paired_data]

    # Prepare result
    result = {
        'sequence': input_sequence,
        'sequence_length': len(input_sequence),
        'base_pairs': [(int(i), int(j)) for i, j in base_pairs_sorted],  # Convert to Python int
        'confidence_scores': [float(score) for score in confidences_sorted],  # Convert to Python float
        'cycling_steps': config.get('cycling_steps', 6),
        'device': device,
        'threshold': threshold,
        'total_pairs': len(base_pairs_sorted)
    }

    # Save output if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = {
            'result': result,
            'metadata': {
                'model_path': model_path,
                'config_path': config_path,
                'prediction_params': config
            }
        }

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"Results saved to: {output_path}")

    return {
        "result": result,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "input_sequence": input_sequence,
            "config": config,
            "device_used": device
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
        help='RNA sequence to predict (A, C, G, U, N allowed)'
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
        help='Number of recycling steps for iterative refinement'
    )
    parser.add_argument(
        '--device',
        choices=['auto', 'cpu', 'cuda'],
        help='Device to run on (default: auto)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        help='Confidence threshold for base pair prediction (default: 0.5)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print detailed prediction results'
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
        if args.model_path:
            cli_overrides['model_path'] = args.model_path
        if args.config_path:
            cli_overrides['config_path'] = args.config_path
        if args.cycling:
            cli_overrides['cycling_steps'] = args.cycling
        if args.device:
            cli_overrides['device'] = args.device
        if args.threshold:
            cli_overrides['confidence_threshold'] = args.threshold

        # Run prediction
        result = run_rna_structure_predict(
            input_sequence=args.input,
            output_file=args.output,
            config=config,
            **cli_overrides
        )

        # Display results
        prediction_result = result['result']
        print("\n" + "=" * 60)
        print("RNA Secondary Structure Prediction Results")
        print("=" * 60)
        print(f"Sequence: {prediction_result['sequence']}")
        print(f"Length: {prediction_result['sequence_length']} nucleotides")
        print(f"Device: {prediction_result['device']}")
        print(f"Cycling steps: {prediction_result['cycling_steps']}")
        print(f"Total predicted pairs: {prediction_result['total_pairs']}")

        if args.verbose:
            print("\n" + format_base_pairs(
                prediction_result['base_pairs'],
                prediction_result['confidence_scores'],
                prediction_result['sequence']
            ))

        if result.get('output_file'):
            print(f"\nDetailed results saved to: {result['output_file']}")

        print(f"✅ Success: Predicted {prediction_result['total_pairs']} base pairs")
        return 0

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)