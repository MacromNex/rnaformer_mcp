#!/usr/bin/env python3
"""Example wrapper around the authoritative RNAformer model manager.

The production manager owns artifact URLs, hashes, retry behavior, and the
single official ``test_sets`` dataset catalog.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    import rna_model_manager
except ImportError as exc:
    print(f"Error importing the RNAformer model manager: {exc}")
    raise SystemExit(1) from exc


MODEL_NAMES = tuple(rna_model_manager.MODELS_INFO)
DATASET_NAMES = tuple(rna_model_manager.DATASETS_INFO)


def manager_config(base_dir: str) -> dict[str, str]:
    """Build production-manager paths for the example base directory."""
    base_path = Path(base_dir).expanduser()
    return {
        "base_dir": str(base_path),
        "models_dir": str(base_path / "models"),
        "data_dir": str(base_path / "data"),
    }


def run_actions(
    actions: Iterable[tuple[str, str | None, str | None]],
    args: argparse.Namespace,
) -> int:
    """Delegate one or more actions and preserve failure status."""
    failed = False
    for action, model_name, dataset_name in actions:
        response = rna_model_manager.run_rna_model_manager(
            action,
            model_name=model_name,
            dataset_name=dataset_name,
            output_file=args.output,
            config=manager_config(args.base_dir),
        )
        if response.get("status") != "success":
            failed = True
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Delegate RNAformer model/dataset management to scripts/rna_model_manager.py"
    )
    parser.add_argument(
        "--base_dir",
        default="examples",
        help="Base directory for downloads (default: examples)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Optional relative output path under the configured output root",
    )

    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--all", "-a", action="store_true", help="Download all models and test_sets")
    actions.add_argument("--models", action="store_true", help="Download all four models")
    actions.add_argument("--datasets", action="store_true", help="Download test_sets")
    actions.add_argument("--model", choices=MODEL_NAMES, help="Download one model")
    actions.add_argument("--dataset", choices=DATASET_NAMES, help="Download the official dataset artifact")
    actions.add_argument("--list_models", "-lm", action="store_true", help="List models")
    actions.add_argument("--list_datasets", "-ld", action="store_true", help="List datasets")
    actions.add_argument("--status", "-s", action="store_true", help="Show download status")
    actions.add_argument("--create_samples", action="store_true", help="Create sample files")
    return parser


def actions_for_args(args: argparse.Namespace) -> list[tuple[str, str | None, str | None]]:
    """Translate the example CLI to production manager actions."""
    if args.list_models:
        return [("list_models", None, None)]
    if args.list_datasets:
        return [("list_datasets", None, None)]
    if args.status:
        return [("status", None, None)]
    if args.create_samples:
        return [("create_samples", None, None)]
    if args.model:
        return [("download", args.model, None)]
    if args.dataset:
        return [("download", None, args.dataset)]
    if args.models:
        return [("download", name, None) for name in MODEL_NAMES]
    if args.datasets:
        return [("download", None, "test_sets")]
    if args.all:
        return [
            *(("download", name, None) for name in MODEL_NAMES),
            ("download", None, "test_sets"),
        ]
    return []


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    actions = actions_for_args(args)
    if not actions:
        build_parser().print_help()
        return 1

    try:
        return run_actions(actions, args)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
