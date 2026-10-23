"""Regression tests for example-script delegation to production helpers."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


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
