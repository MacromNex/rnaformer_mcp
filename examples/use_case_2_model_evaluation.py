#!/usr/bin/env python3
"""Evaluate RNAformer on the official test sets through the production CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


scripts_path = Path(__file__).parent.parent / "scripts"
if str(scripts_path) not in sys.path:
    sys.path.insert(0, str(scripts_path))

import rna_model_evaluate


def save_evaluation_results(results: dict, output_file: str) -> None:
    """Save evaluation JSON under the configured output root."""
    output_path = rna_model_evaluate.resolve_output_path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(results, handle, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RNAformer on the official test_sets fixture. This "
            "example delegates loading, inference, and metrics to "
            "scripts/rna_model_evaluate.py."
        )
    )
    parser.add_argument(
        "--state_dict",
        type=str,
        default="examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth",
        help="Path to model state dict (.pth file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="examples/models/RNAformer_32M_config_intra_family_finetuned.yml",
        help="Path to model config (.yml file)",
    )
    parser.add_argument(
        "--cycling",
        "-c",
        type=int,
        default=6,
        help="Number of recycling steps (default: 6)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on (default: auto)",
    )
    parser.add_argument(
        "--eval_synthetic",
        "-y",
        action="store_true",
        help="Evaluate the synthetic selector",
    )
    parser.add_argument(
        "--eval_bprna",
        "-b",
        action="store_true",
        help="Evaluate the BPRNA selector",
    )
    parser.add_argument(
        "--save_predictions",
        "-s",
        action="store_true",
        help="Retained for CLI compatibility; per-sample metrics are included",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Output JSON path under the configured output root",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.eval_synthetic and args.eval_bprna:
        parser.error("--eval_synthetic and --eval_bprna are mutually exclusive")

    if args.eval_synthetic:
        input_dataset = "synthetic"
    elif args.eval_bprna:
        input_dataset = "bprna"
    else:
        input_dataset = "all"

    config = {
        "model_path": args.state_dict,
        "config_path": args.config,
        "cycling_steps": args.cycling,
        "device": args.device,
    }
    try:
        response = rna_model_evaluate.run_rna_model_evaluate(
            input_dataset,
            output_file=args.output,
            config=config,
        )
    except Exception as exc:
        print(f"Error running model evaluation: {exc}", file=sys.stderr)
        return 1

    result = response["result"]
    print(
        f"Evaluated {result.get('requested_dataset', input_dataset)} on "
        f"{result.get('total_datasets', len(result.get('dataset_results', {})))} "
        "dataset(s)."
    )
    for dataset_name, dataset_result in result.get("dataset_results", {}).items():
        metrics = dataset_result.get("overall_metrics", {})
        print(
            f"  {dataset_name}: {dataset_result.get('processed_count', 0)} samples, "
            f"F1={metrics.get('f1_score', 0.0):.4f}, "
            f"MCC={metrics.get('mcc', 0.0):.4f}"
        )
    if response.get("output_file"):
        print(f"Results saved to: {response['output_file']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
