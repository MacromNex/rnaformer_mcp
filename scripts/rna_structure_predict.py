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
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from path_policy import resolve_output_path
import rnaformer_runtime
from output_schema import versioned_document

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_path": "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
    "config_path": "examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
    "cycling_steps": 6,
    "device": "auto",
    "confidence_threshold": 0.5,
    "auto_convert_dna": True,
    "default_sequence": "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"
}
NESTED_CONFIG_SECTIONS = {"model", "processing", "input", "output"}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def normalize_prediction_config(
    config: Optional[Dict[str, Any]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Normalize documented nested config sections to flat runtime keys."""
    normalized = dict(DEFAULT_CONFIG)
    provided = dict(config or {})

    model_config = provided.get("model")
    if isinstance(model_config, dict):
        for source_key, runtime_key in {
            "path": "model_path",
            "config_path": "config_path",
            "device": "device",
        }.items():
            if source_key in model_config:
                normalized[runtime_key] = model_config[source_key]

    processing_config = provided.get("processing")
    if isinstance(processing_config, dict):
        for source_key, runtime_key in {
            "cycling_steps": "cycling_steps",
            "confidence_threshold": "confidence_threshold",
        }.items():
            if source_key in processing_config:
                normalized[runtime_key] = processing_config[source_key]

    input_config = provided.get("input")
    if isinstance(input_config, dict):
        for source_key, runtime_key in {
            "default_sequence": "default_sequence",
            "auto_convert_dna": "auto_convert_dna",
        }.items():
            if source_key in input_config:
                normalized[runtime_key] = input_config[source_key]

    for key, value in provided.items():
        if key in NESTED_CONFIG_SECTIONS or key.startswith("_"):
            continue
        normalized[key] = value
    normalized.update(overrides)
    return normalized


def sequence2index_vector(seq: str):
    """
    Convert RNA sequence to numerical tensor. Inlined from original use case.
    A=0, C=1, G=2, U=3, N=4 (unknown)
    """
    return rnaformer_runtime.sequence2index_vector(seq)


def validate_rna_sequence(sequence: str, auto_convert_dna: bool = False) -> bool:
    """Validate RNA sequence contains only valid characters."""
    if auto_convert_dna:
        sequence = sequence.replace("T", "U").replace("t", "u")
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
    output_path = resolve_output_path(output_file) if output_file else None

    # Setup
    config = normalize_prediction_config(config, **kwargs)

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

    # Check model files exist
    model_path = config['model_path']
    config_path = config['config_path']

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "To download models and configs, run: bash repo/RNAformer/download_all_models.sh"
        )

    model_config = rnaformer_runtime.load_model_config(config_path)
    input_sequence = rnaformer_runtime.validate_sequence(
        input_sequence,
        model_config,
        auto_convert_dna=bool(config.get('auto_convert_dna', True)),
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "To download models, run: bash repo/RNAformer/download_all_models.sh"
        )

    print(f"Using device: {device}")
    print(f"Input sequence length: {len(input_sequence)}")
    print(f"Cycling steps: {cycling_steps}")

    model, model_config, device = rnaformer_runtime.load_model(
        config_path,
        model_path,
        device=device,
        cycling_steps=cycling_steps,
        config=model_config,
    )
    result = rnaformer_runtime.predict_structure(
        model,
        model_config,
        input_sequence,
        device=device,
        confidence_threshold=threshold,
        cycling_steps=cycling_steps,
    )

    # Save output if requested
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = versioned_document(
            result,
            {
                'model_path': model_path,
                'config_path': config_path,
                'prediction_params': config,
                'raw_total_pairs': result['raw_total_pairs'],
                'decode_strategy': result['decode_strategy'],
                'cycling_applied': result['cycling_applied'],
            },
        )

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"Results saved to: {output_path}")

    return {
        "result": result,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "input_sequence": input_sequence,
            "config": config,
            "device_used": device,
            "raw_total_pairs": result['raw_total_pairs'],
            "decode_strategy": result['decode_strategy'],
            "cycling_applied": result['cycling_applied'],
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
