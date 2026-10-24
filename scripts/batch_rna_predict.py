#!/usr/bin/env python3
"""Run RNA secondary-structure prediction for a FASTA-like sequence file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union


_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for _import_path in (_SRC_DIR, _SCRIPT_DIR):
    if str(_import_path) not in sys.path:
        sys.path.insert(0, str(_import_path))

from path_policy import resolve_output_path
import rnaformer_runtime
from output_schema import SCHEMA_VERSION
from rna_structure_predict import DEFAULT_CONFIG


def read_sequences(sequences_file: Union[str, Path]) -> list[str]:
    """Read FASTA-like records, rejecting empty input."""
    sequences: list[str] = []
    current: list[str] = []
    record_seen = False

    with open(sequences_file) as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith(">"):
                if record_seen:
                    sequences.append("".join(current))
                current = []
                record_seen = True
                continue
            current.append(line)
            record_seen = True

    if record_seen:
        sequences.append("".join(current))
    if not sequences:
        raise ValueError("Batch input is empty")
    return sequences


def _write_payload(output_path: Optional[Path], payload: dict[str, Any]) -> None:
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)


def run_batch_rna_predict(
    input_sequences: Sequence[str],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[dict[str, Any]] = None,
    **kwargs,
) -> dict[str, Any]:
    """Predict each sequence and return one result record per input."""
    output_path = resolve_output_path(output_file) if output_file else None
    resolved_config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}
    device = rnaformer_runtime.resolve_device(
        resolved_config.get("device", "auto")
    )
    cycling_steps = rnaformer_runtime.validate_cycling_steps(
        resolved_config.get("cycling_steps", 6)
    )
    threshold = rnaformer_runtime.validate_threshold(
        resolved_config.get("confidence_threshold", 0.5)
    )

    results: list[dict[str, Any]] = []
    model = None
    model_config = None
    setup_error = None
    try:
        config_path = resolved_config["config_path"]
        model_path = resolved_config["model_path"]
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model_config = rnaformer_runtime.load_model_config(config_path)
        model, model_config, device = rnaformer_runtime.load_model(
            config_path,
            model_path,
            device=device,
            cycling_steps=cycling_steps,
            config=model_config,
        )
    except Exception as exc:
        setup_error = str(exc)

    for index, sequence in enumerate(input_sequences, start=1):
        if setup_error is not None:
            results.append(
                {
                    "sequence_id": index,
                    "success": False,
                    "error": setup_error,
                }
            )
            continue

        try:
            normalized_sequence = rnaformer_runtime.validate_sequence(
                sequence,
                model_config,
                auto_convert_dna=bool(
                    resolved_config.get("auto_convert_dna", True)
                ),
            )
            prediction = rnaformer_runtime.predict_structure(
                model,
                model_config,
                normalized_sequence,
                device=device,
                confidence_threshold=threshold,
                cycling_steps=cycling_steps,
            )
            results.append(
                {
                    "sequence_id": index,
                    "success": True,
                    **prediction,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "sequence_id": index,
                    "success": False,
                    "error": str(exc),
                }
            )

    failed_sequences = sum(not result["success"] for result in results)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "batch_results": results,
        "total_sequences": len(results),
        "successful_sequences": len(results) - failed_sequences,
        "failed_sequences": failed_sequences,
        "output_file": str(output_path) if output_path else None,
    }
    _write_payload(output_path, payload)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run RNAformer prediction for multiple sequences."
    )
    parser.add_argument("--sequences_file", required=True)
    parser.add_argument("--output", "-o")
    parser.add_argument("--config", "-c")
    parser.add_argument("--model_path")
    parser.add_argument("--config_path")
    parser.add_argument("--cycling", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
    )
    args = parser.parse_args(argv)

    output_path = resolve_output_path(args.output) if args.output else None
    config = None
    if args.config:
        with open(args.config) as handle:
            config = json.load(handle)

    overrides: dict[str, Any] = {}
    if args.model_path is not None:
        overrides["model_path"] = args.model_path
    if args.config_path is not None:
        overrides["config_path"] = args.config_path
    if args.cycling is not None:
        overrides["cycling_steps"] = args.cycling
    if args.threshold is not None:
        overrides["confidence_threshold"] = args.threshold
    if args.device is not None:
        overrides["device"] = args.device

    try:
        sequences = read_sequences(args.sequences_file)
        payload = run_batch_rna_predict(
            sequences,
            output_file=args.output,
            config=config,
            **overrides,
        )
    except Exception as exc:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "batch_results": [],
            "total_sequences": 0,
            "successful_sequences": 0,
            "failed_sequences": 0,
            "output_file": str(output_path) if output_path else None,
            "error": str(exc),
        }
        _write_payload(output_path, payload)
        print(f"Error during batch prediction: {exc}")
        return 1

    if payload["failed_sequences"]:
        print(
            f"Batch prediction completed with {payload['failed_sequences']} "
            "failed sequence(s)"
        )
        return 1

    print(
        f"Batch prediction completed successfully for "
        f"{payload['successful_sequences']} sequence(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
