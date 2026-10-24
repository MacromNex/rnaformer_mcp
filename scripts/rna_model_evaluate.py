#!/usr/bin/env python3
"""
Script: rna_model_evaluate.py
Description: Evaluate RNAformer models on test datasets

Original Use Case: examples/use_case_2_model_evaluation.py
Dependencies Removed: Inlined utility functions and official fixture loading

Usage:
    python scripts/rna_model_evaluate.py --input <dataset_type> --output <output_file>

Example:
    python scripts/rna_model_evaluate.py --input pdb_ts1 --output results/evaluation.json
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import math
import numbers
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
import pandas as pd

import rna_model_manager
import rnaformer_runtime
from output_schema import versioned_document

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_path": "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
    "config_path": "examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
    "data_dir": "examples/data",
    "device": "auto",
    "batch_size": 1,
    "cycling_steps": 6,
    "confidence_threshold": 0.5,
    "auto_convert_dna": True,
    "max_samples_per_dataset": None,
    "test_sets_file": "test_sets.plk",
    "datasets": ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"],
}

DATASET_SELECTORS = {
    "synthetic": "synthetic_test",
    "bprna": "bprna_ts0",
    "pdb_ts1": "pdb_ts1",
    "pdb_ts2": "pdb_ts2",
    "pdb_ts3": "pdb_ts3",
    "pdb_ts_hard": "pdb_ts_hard",
}
ALL_DATASETS = ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
TEST_SETS_FILENAME = "test_sets.plk"
OFFICIAL_FIELDS = ("sequence", "pos1id", "pos2id", "is_pdb")
NESTED_CONFIG_SECTIONS = {"model", "evaluation", "datasets", "metrics", "output"}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def sequence2index_vector(seq: str):
    """
    Convert RNA sequence to numerical tensor. Inlined from original use case.
    A=0, C=1, G=2, U=3, N=4 (unknown)
    """
    return rnaformer_runtime.sequence2index_vector(seq)


def validate_sample_limit(value: Any) -> Optional[int]:
    """Validate an optional nonnegative per-dataset sample limit."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            "max_samples_per_dataset must be a nonnegative integer or null."
        )
    limit = int(value)
    if limit < 0:
        raise ValueError(
            "max_samples_per_dataset must be a nonnegative integer or null."
        )
    return limit


def normalize_evaluation_config(
    config: Optional[Dict[str, Any]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Normalize documented nested config sections to flat runtime keys."""
    normalized = dict(DEFAULT_CONFIG)
    provided = dict(config or {})

    model_config = provided.get("model")
    if isinstance(model_config, dict):
        model_mapping = {
            "path": "model_path",
            "config_path": "config_path",
            "device": "device",
        }
        for source_key, runtime_key in model_mapping.items():
            if source_key in model_config:
                normalized[runtime_key] = model_config[source_key]

    evaluation_config = provided.get("evaluation")
    if isinstance(evaluation_config, dict):
        evaluation_mapping = {
            "cycling_steps": "cycling_steps",
            "confidence_threshold": "confidence_threshold",
            "batch_size": "batch_size",
            "max_samples_per_dataset": "max_samples_per_dataset",
        }
        for source_key, runtime_key in evaluation_mapping.items():
            if source_key in evaluation_config:
                normalized[runtime_key] = evaluation_config[source_key]

    datasets_config = provided.get("datasets")
    if isinstance(datasets_config, dict):
        dataset_mapping = {
            "test_data_dir": "data_dir",
            "test_sets_file": "test_sets_file",
        }
        for source_key, runtime_key in dataset_mapping.items():
            if source_key in datasets_config:
                normalized[runtime_key] = datasets_config[source_key]

    for key, value in provided.items():
        if key in NESTED_CONFIG_SECTIONS or key.startswith("_"):
            continue
        normalized[key] = value
    normalized.update(overrides)
    normalized["max_samples_per_dataset"] = validate_sample_limit(
        normalized.get("max_samples_per_dataset")
    )
    return normalized


def calculate_metrics(
    predicted_matrix: np.ndarray,
    true_matrix: np.ndarray,
) -> Dict[str, Union[int, float]]:
    """
    Calculate full-matrix binary metrics for one RNA structure prediction.
    """
    predicted = np.asarray(predicted_matrix, dtype=bool)
    target = np.asarray(true_matrix, dtype=bool)
    if predicted.shape != target.shape:
        raise ValueError(
            "Predicted and target matrix shapes differ: "
            f"{predicted.shape} != {target.shape}"
        )
    if predicted.ndim != 2 or predicted.shape[0] != predicted.shape[1]:
        raise ValueError(
            f"Expected square matrices, got shape {predicted.shape}"
        )

    tp = int(np.sum(predicted & target))
    tn = int(np.sum(~predicted & ~target))
    fp = int(np.sum(predicted & ~target))
    fn = int(np.sum(~predicted & target))
    metrics = _metrics_from_counts(tp, tn, fp, fn)
    metrics["solved"] = int(np.array_equal(predicted, target))
    return metrics


def _metrics_from_counts(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
) -> Dict[str, Union[int, float]]:
    """Derive binary metrics from a full-matrix confusion count."""
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    mcc_product = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    denominator = math.sqrt(float(mcc_product)) if mcc_product else 0.0
    mcc = (
        (tp * tn - fp * fn) / denominator
        if denominator > 0
        else 0.0
    )
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "f1": float(f1_score),
        "mcc": float(mcc),
    }


def resolve_evaluation_datasets(input_dataset: str) -> List[str]:
    """Return official selectors for a public evaluation dataset choice."""
    if input_dataset == "all":
        return list(ALL_DATASETS)
    if input_dataset not in DATASET_SELECTORS:
        choices = ", ".join(sorted([*DATASET_SELECTORS, "all"]))
        raise ValueError(
            f"Unknown evaluation dataset {input_dataset!r}; expected {choices}."
        )
    return [DATASET_SELECTORS[input_dataset]]


def validate_test_sets_fixture(fixture_path: Union[str, Path]) -> Dict[str, Any]:
    """Validate the pinned official fixture before any pickle deserialization."""
    fixture_path = Path(fixture_path).expanduser().resolve()
    if not fixture_path.is_file():
        raise FileNotFoundError(
            f"Official test fixture not found: {fixture_path}. "
            "Download it with: python scripts/rna_model_manager.py "
            "--action download --dataset test_sets"
        )

    dataset_info = rna_model_manager.DATASETS_INFO["test_sets"]
    expected_size = int(dataset_info["size_bytes"])
    expected_sha256 = str(dataset_info["sha256"])
    valid, actual_size, actual_sha256 = rna_model_manager.validate_file(
        fixture_path,
        expected_size,
        expected_sha256,
    )
    if not valid:
        raise ValueError(
            f"Invalid test_sets.plk fixture at {fixture_path}: "
            f"expected {expected_size} bytes and SHA-256 {expected_sha256}; "
            f"got {actual_size} bytes and SHA-256 {actual_sha256}."
        )

    return {
        "source_file": str(fixture_path),
        "size_bytes": actual_size,
        "sha256": actual_sha256,
    }


def load_official_test_sets(
    data_dir: Union[str, Path],
    filename: str = TEST_SETS_FILENAME,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Validate and load the official consolidated test-set pickle."""
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("test_sets_file must be a plain file name.")
    fixture_path = Path(data_dir).expanduser() / filename
    fixture_metadata = validate_test_sets_fixture(fixture_path)
    test_sets = pd.read_pickle(fixture_metadata["source_file"])
    if not isinstance(test_sets, dict):
        raise ValueError(
            f"Official test_sets.plk must contain a dataset mapping, "
            f"got {type(test_sets).__name__}."
        )

    return test_sets, fixture_metadata


def _sequence_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        return "".join(str(base) for base in value)
    raise ValueError(
        f"Official sequence must be text or a character sequence, "
        f"got {type(value).__name__}."
    )


def _sample_id(row: pd.Series, row_index: Any) -> str:
    for key in ("Id", "id", "pk"):
        value = row.get(key)
        if value is not None and not pd.isna(value):
            return str(value)
    return str(row_index)


def build_target_matrix(
    sequence_length: int,
    pos1id: Any,
    pos2id: Any,
) -> np.ndarray:
    """Build the official symmetric pair matrix from position lists."""
    target = np.zeros((sequence_length, sequence_length), dtype=np.int8)
    positions_1 = list(pos1id)
    positions_2 = list(pos2id)
    if len(positions_1) != len(positions_2):
        raise ValueError(
            "Official pos1id and pos2id must have equal lengths; "
            f"got {len(positions_1)} and {len(positions_2)}."
        )

    for first, second in zip(positions_1, positions_2):
        try:
            first_index = int(first)
            second_index = int(second)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid official pair positions: {(first, second)!r}."
            ) from exc
        if not (
            0 <= first_index < sequence_length
            and 0 <= second_index < sequence_length
        ):
            raise ValueError(
                f"Official pair positions {(first_index, second_index)} "
                f"fall outside sequence length {sequence_length}."
            )
        target[first_index, second_index] = 1
        target[second_index, first_index] = 1
    return target


def load_evaluation_dataset(
    selector: str,
    test_sets: Dict[str, pd.DataFrame],
    model_config: Any,
    *,
    source_file: str,
    auto_convert_dna: bool = True,
    max_samples_per_dataset: Optional[int] = None,
) -> Dict[str, Any]:
    """Convert one official fixture subset and retain exclusion provenance."""
    if selector not in test_sets:
        raise ValueError(
            f"Official test_sets.plk is missing dataset {selector!r}."
        )
    frame = test_sets[selector]
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(
            f"Official test_sets.plk dataset {selector!r} is not a DataFrame."
        )
    missing_fields = [field for field in OFFICIAL_FIELDS if field not in frame]
    if missing_fields:
        raise ValueError(
            f"Official dataset {selector} is missing field(s): "
            f"{', '.join(missing_fields)}."
        )

    rnaformer_config = getattr(model_config, "RNAformer", model_config)
    max_len = getattr(rnaformer_config, "max_len", None)
    if (
        isinstance(max_len, bool)
        or not isinstance(max_len, numbers.Integral)
        or max_len < 0
    ):
        raise ValueError("Model config must define a nonnegative integer max_len.")
    max_len = int(max_len)
    sample_limit = validate_sample_limit(max_samples_per_dataset)

    samples = []
    exclusions = []
    for row_index, row in frame.iterrows():
        source_sequence = _sequence_text(row["sequence"])
        sample_id = _sample_id(row, row_index)
        if len(source_sequence) > max_len:
            exclusions.append(
                {
                    "sample_id": sample_id,
                    "sequence_length": len(source_sequence),
                    "max_len": max_len,
                    "reason": (
                        f"sequence length {len(source_sequence)} exceeds "
                        f"model max_len {max_len}"
                    ),
                }
            )
            continue
        sequence = rnaformer_runtime.validate_sequence(
            source_sequence,
            model_config,
            auto_convert_dna=auto_convert_dna,
        )
        samples.append(
            {
                "sample_id": sample_id,
                "sequence": sequence,
                "structure_matrix": build_target_matrix(
                    len(sequence),
                    row["pos1id"],
                    row["pos2id"],
                ),
                "length": len(sequence),
                "is_pdb": bool(row["is_pdb"]),
                "dataset": selector,
                "source_file": source_file,
            }
        )

    supported_count = len(samples)
    if sample_limit is None:
        selected_samples = samples
    else:
        selected_samples = samples[:sample_limit]
    limit_skipped_count = supported_count - len(selected_samples)

    return {
        "samples": selected_samples,
        "source_count": len(frame),
        "supported_count": supported_count,
        "processed_count": len(selected_samples),
        "excluded_count": len(exclusions),
        "excluded_sample_ids": [
            exclusion["sample_id"] for exclusion in exclusions
        ],
        "exclusions": exclusions,
        "sample_limit": sample_limit,
        "limit_skipped_count": limit_skipped_count,
    }


def load_evaluation_samples(
    selector: str,
    test_sets: Dict[str, pd.DataFrame],
    model_config: Any,
    *,
    source_file: str,
    auto_convert_dna: bool = True,
    max_samples_per_dataset: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return only the selected samples from an official fixture subset."""
    return load_evaluation_dataset(
        selector,
        test_sets,
        model_config,
        source_file=source_file,
        auto_convert_dna=auto_convert_dna,
        max_samples_per_dataset=max_samples_per_dataset,
    )["samples"]


def aggregate_metrics(
    sample_results: List[Dict[str, Any]],
) -> Dict[str, Union[int, float]]:
    """Average per-sample metrics and compute the exact-solved rate."""
    totals = {
        key: sum(int(result[key]) for result in sample_results)
        for key in ("tp", "tn", "fp", "fn")
    }
    sample_count = len(sample_results)
    solved_count = sum(
        int(result.get("solved", 0)) for result in sample_results
    )
    overall = _metrics_from_counts(**totals)
    for metric_name in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f1",
        "mcc",
    ):
        overall[metric_name] = float(
            np.mean(
                [float(result[metric_name]) for result in sample_results]
            )
            if sample_results
            else 0.0
        )
    overall.update(
        {
            "total_tp": totals["tp"],
            "total_tn": totals["tn"],
            "total_fp": totals["fp"],
            "total_fn": totals["fn"],
            "solved_count": solved_count,
            "solved_rate": (
                solved_count / sample_count if sample_count else 0.0
            ),
            "total_samples": sample_count,
        }
    )
    return overall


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
        input_dataset: Dataset to evaluate ('synthetic', 'bprna', 'pdb_ts1',
            'pdb_ts2', 'pdb_ts3', 'pdb_ts_hard', or 'all')
        output_file: Path to save output (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Evaluation results for each dataset
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_rna_model_evaluate("pdb_ts1", "evaluation.json")
        >>> print(result['result']['dataset_results']['pdb_ts1']
        ...       ['overall_metrics']['f1_score'])
    """
    output_path = resolve_output_path(output_file) if output_file else None

    # Normalize both documented nested config sections and flat overrides.
    config = normalize_evaluation_config(config, **kwargs)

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

    # Resolve public names to selectors inside the official fixture.
    selectors_to_eval = resolve_evaluation_datasets(input_dataset)

    model_path = config['model_path']
    config_path = config['config_path']

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "To download models and configs, run: bash repo/RNAformer/download_all_models.sh"
        )

    model_config = rnaformer_runtime.load_model_config(config_path)
    test_sets, fixture_metadata = load_official_test_sets(
        config["data_dir"],
        filename=config["test_sets_file"],
    )
    test_data_by_dataset = {
        selector: load_evaluation_dataset(
            selector,
            test_sets,
            model_config,
            source_file=fixture_metadata["source_file"],
            auto_convert_dna=bool(config.get("auto_convert_dna", True)),
            max_samples_per_dataset=config["max_samples_per_dataset"],
        )
        for selector in selectors_to_eval
    }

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

    for selector in selectors_to_eval:
        print(f"\nEvaluating on {selector} dataset...")

        dataset_data = test_data_by_dataset[selector]
        test_data = dataset_data["samples"]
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
                is_pdb=sample["is_pdb"],
            )
            probabilities = np.asarray(probabilities)
            predictions = probabilities > threshold
            pair_analysis = rnaformer_runtime.analyze_probability_matrix(
                probabilities,
                threshold=threshold,
            )

            # Calculate metrics
            metrics = calculate_metrics(predictions, true_matrix)
            metrics['sample_id'] = sample["sample_id"]
            metrics['dataset'] = selector
            metrics['source_file'] = fixture_metadata["source_file"]
            metrics['sequence'] = sequence
            metrics['sequence_length'] = len(sequence)
            metrics['is_pdb'] = sample["is_pdb"]
            metrics['raw_total_pairs'] = pair_analysis['raw_total_pairs']
            metrics['total_pairs'] = pair_analysis['total_pairs']
            metrics['decode_strategy'] = pair_analysis['decode_strategy']
            metrics['cycling_applied'] = rnaformer_runtime.applied_cycling_steps(
                model
            )
            sample_results.append(metrics)

        overall_metrics = aggregate_metrics(sample_results)
        processed_count = len(sample_results)
        all_results[selector] = {
            "dataset": selector,
            "requested_dataset": input_dataset,
            "source_file": fixture_metadata["source_file"],
            "fixture_size_bytes": fixture_metadata["size_bytes"],
            "fixture_sha256": fixture_metadata["sha256"],
            "overall_metrics": overall_metrics,
            "sample_count": len(test_data),
            "source_count": dataset_data["source_count"],
            "supported_count": dataset_data["supported_count"],
            "processed_count": processed_count,
            "processed_samples": processed_count,
            "excluded_count": dataset_data["excluded_count"],
            "excluded_sample_ids": dataset_data["excluded_sample_ids"],
            "exclusions": dataset_data["exclusions"],
            "sample_limit": dataset_data["sample_limit"],
            "limit_skipped_count": dataset_data["limit_skipped_count"],
            "sample_ids": [sample["sample_id"] for sample in test_data],
            "sample_results": sample_results,
        }

    evaluation_time = time.time() - start_time

    # Prepare final results
    result = {
        'dataset_results': all_results,
        'evaluation_time_seconds': float(evaluation_time),
        'total_datasets': len(selectors_to_eval),
        'requested_dataset': input_dataset,
        'datasets_evaluated': selectors_to_eval,
        'source_file': fixture_metadata["source_file"],
        'fixture_size_bytes': fixture_metadata["size_bytes"],
        'fixture_sha256': fixture_metadata["sha256"],
        'source_count': sum(
            result["source_count"] for result in all_results.values()
        ),
        'processed_count': sum(
            result["processed_count"] for result in all_results.values()
        ),
        'excluded_count': sum(
            result["excluded_count"] for result in all_results.values()
        ),
        'excluded_sample_ids': [
            sample_id
            for result in all_results.values()
            for sample_id in result["excluded_sample_ids"]
        ],
        'device_used': device,
        'model_config': config,
        'decode_strategy': rnaformer_runtime.DECODE_STRATEGY,
        'cycling_applied': rnaformer_runtime.applied_cycling_steps(model),
    }

    # Save output if requested
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON
        output_data = versioned_document(
            result,
            {
                'model_path': model_path,
                'config_path': config_path,
                'source_file': fixture_metadata["source_file"],
                'fixture_size_bytes': fixture_metadata["size_bytes"],
                'fixture_sha256': fixture_metadata["sha256"],
                'evaluation_params': config,
                'decode_strategy': rnaformer_runtime.DECODE_STRATEGY,
                'cycling_applied': rnaformer_runtime.applied_cycling_steps(model),
                'timestamp': time.time()
            },
        )

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"\nResults saved to: {output_path}")

    return {
        "result": result,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "requested_dataset": input_dataset,
            "datasets_evaluated": selectors_to_eval,
            "source_file": fixture_metadata["source_file"],
            "fixture_size_bytes": fixture_metadata["size_bytes"],
            "fixture_sha256": fixture_metadata["sha256"],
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
        choices=[*DATASET_SELECTORS, 'all'],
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
        '--data_dir',
        help='Directory containing the validated official test_sets.plk'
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
        if args.data_dir is not None:
            cli_overrides['data_dir'] = args.data_dir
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
