"""Regression tests for example-script delegation to production helpers."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))


def test_model_management_example_delegates_to_authoritative_manager(
    tmp_path: Path,
    monkeypatch,
) -> None:
    example = importlib.import_module("use_case_3_download_models")
    calls: list[dict] = []

    def fake_manager(action: str, **kwargs):
        calls.append({"action": action, **kwargs})
        return {"status": "success", "result": {}, "output_file": None}

    monkeypatch.setattr(
        example.rna_model_manager,
        "run_rna_model_manager",
        fake_manager,
    )
    artifacts = tmp_path / "artifacts"

    exit_code = example.main(
        [
            "--dataset",
            "test_sets",
            "--base_dir",
            str(artifacts),
        ]
    )

    assert exit_code == 0
    assert calls == [
        {
            "action": "download",
            "model_name": None,
            "dataset_name": "test_sets",
            "output_file": None,
            "config": {
                "base_dir": str(artifacts),
                "models_dir": str(artifacts / "models"),
                "data_dir": str(artifacts / "data"),
            },
        }
    ]


@pytest.mark.parametrize(
    ("arguments", "expected_dataset"),
    [
        ([], "all"),
        (["--eval_synthetic"], "synthetic"),
        (["--eval_bprna"], "bprna"),
    ],
)
def test_model_evaluation_example_delegates_to_production_evaluator(
    arguments: list[str],
    expected_dataset: str,
    monkeypatch,
) -> None:
    example = importlib.import_module("use_case_2_model_evaluation")
    calls: list[dict] = []

    def fake_evaluate(input_dataset: str, output_file=None, config=None, **kwargs):
        calls.append(
            {
                "input_dataset": input_dataset,
                "output_file": output_file,
                "config": config,
                "kwargs": kwargs,
            }
        )
        return {
            "status": "success",
            "result": {
                "requested_dataset": input_dataset,
                "dataset_results": {},
            },
            "output_file": output_file,
        }

    monkeypatch.setattr(
        example.rna_model_evaluate,
        "run_rna_model_evaluate",
        fake_evaluate,
    )

    exit_code = example.main(
        [
            *arguments,
            "--state_dict",
            "model.pth",
            "--config",
            "model.yml",
            "--cycling",
            "3",
            "--device",
            "cpu",
            "--output",
            "evaluation/result.json",
        ]
    )

    assert exit_code == 0
    assert calls == [
        {
            "input_dataset": expected_dataset,
            "output_file": "evaluation/result.json",
            "config": {
                "model_path": "model.pth",
                "config_path": "model.yml",
                "cycling_steps": 3,
                "device": "cpu",
            },
            "kwargs": {},
        }
    ]


def test_model_evaluation_example_contains_no_fabricated_ground_truth() -> None:
    source = (EXAMPLES / "use_case_2_model_evaluation.py").read_text()

    assert "run_rna_model_evaluate" in source
    assert "np.random" not in source
    assert "Random for demo" not in source
