"""Regression tests for shipped config normalization and public docs."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def script_module(name: str):
    return importlib.import_module(name)


def shipped_config(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text())


def test_shipped_prediction_config_normalizes_documented_keys() -> None:
    prediction = script_module("rna_structure_predict")

    normalized = prediction.normalize_prediction_config(
        shipped_config("rna_structure_predict_config.json")
    )

    assert normalized["model_path"] == (
        "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth"
    )
    assert normalized["config_path"] == (
        "examples/models/RNAformer_32M_config_intra_family_finetuned.yml"
    )
    assert normalized["device"] == "auto"
    assert normalized["cycling_steps"] == 6
    assert normalized["confidence_threshold"] == 0.5
    assert normalized["auto_convert_dna"] is True


def test_prediction_runtime_applies_nested_config_and_override_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction = script_module("rna_structure_predict")
    runtime = prediction.rnaformer_runtime
    model_path = tmp_path / "model.pth"
    config_path = tmp_path / "model.yml"
    model_path.touch()
    config_path.touch()
    model_config = SimpleNamespace(RNAformer=SimpleNamespace(max_len=500))
    predict_calls: list[dict] = []
    monkeypatch.setattr(
        runtime,
        "load_model_config",
        lambda path: model_config,
    )
    monkeypatch.setattr(
        runtime,
        "load_model",
        lambda *args, **kwargs: (object(), model_config, "cpu"),
    )

    def fake_predict(model, loaded_config, sequence, **kwargs):
        predict_calls.append(kwargs)
        return {
            "sequence": sequence,
            "sequence_length": len(sequence),
            "base_pairs": [],
            "confidence_scores": [],
            "matrix_pairs": [],
            "matrix_confidence_scores": [],
            "raw_total_pairs": 0,
            "total_pairs": 0,
            "decode_strategy": "greedy_noncrossing",
            "cycling_applied": kwargs["cycling_steps"],
            "device": "cpu",
        }

    monkeypatch.setattr(runtime, "predict_structure", fake_predict)
    nested = {
        "model": {
            "path": str(model_path),
            "config_path": str(config_path),
            "device": "cpu",
        },
        "processing": {
            "cycling_steps": 2,
            "confidence_threshold": 0.25,
        },
        "input": {
            "auto_convert_dna": False,
        },
    }

    response = prediction.run_rna_structure_predict(
        "ACGU",
        config=nested,
        cycling_steps=3,
    )

    assert response["metadata"]["config"]["model_path"] == str(model_path)
    assert response["metadata"]["config"]["cycling_steps"] == 3
    assert response["metadata"]["config"]["confidence_threshold"] == 0.25
    assert response["metadata"]["config"]["auto_convert_dna"] is False
    assert predict_calls[0]["cycling_steps"] == 3
    assert predict_calls[0]["confidence_threshold"] == 0.25


def test_shipped_manager_config_normalizes_documented_keys() -> None:
    manager = script_module("rna_model_manager")

    normalized = manager.normalize_manager_config(
        shipped_config("rna_model_manager_config.json")
    )

    assert normalized["base_dir"] == "examples"
    assert normalized["models_dir"] == "examples/models"
    assert normalized["data_dir"] == "examples/data"
    assert normalized["base_url"] == (
        "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer"
    )
    assert normalized["timeout"] == 30
    assert normalized["retry_attempts"] == 3
    assert normalized["retry_delay"] == 0.5


def test_manager_runtime_applies_nested_config_and_override_precedence(
    tmp_path: Path,
) -> None:
    manager = script_module("rna_model_manager")
    nested = {
        "directories": {
            "base_dir": "nested-base",
            "models_dir": str(tmp_path / "nested-models"),
            "data_dir": str(tmp_path / "nested-data"),
        },
        "download": {
            "base_url": "https://nested.example",
            "timeout": 11,
            "retry_attempts": 4,
            "retry_delay": 0.1,
        },
    }

    response = manager.run_rna_model_manager(
        "list_models",
        config=nested,
        timeout=7,
    )

    runtime_config = response["metadata"]["config"]
    assert runtime_config["base_dir"] == "nested-base"
    assert runtime_config["models_dir"] == str(tmp_path / "nested-models")
    assert runtime_config["data_dir"] == str(tmp_path / "nested-data")
    assert runtime_config["base_url"] == "https://nested.example"
    assert runtime_config["timeout"] == 7
    assert runtime_config["retry_attempts"] == 4


def test_public_docs_use_hex_job_ids_and_model_specific_sequence_limits() -> None:
    readme = (ROOT / "README.md").read_text()
    public_docs = [
        readme,
        (ROOT / "examples" / "README.md").read_text(),
        (ROOT / "scripts" / "README.md").read_text(),
        *[
            path.read_text()
            for path in sorted((ROOT / "reports").glob("*.md"))
        ],
    ]

    assert 'job_id "abc12345"' in readme
    assert 'job_id "abc123"' not in readme
    assert "8 lowercase hexadecimal characters" in readme
    assert all("512" not in document for document in public_docs)
    assert all("batch789" not in document for document in public_docs)
    assert "500/490/200" in readme


def test_public_docs_use_current_fastmcp_install_contract() -> None:
    readme = (ROOT / "README.md").read_text()

    assert "fastmcp install rnaformer src/server.py" not in readme
    assert "fastmcp install mcp-json src/server.py" in readme
    assert "--with-requirements requirements.txt --python 3.10" in readme
    assert "fastmcp dev src/server.py" in readme
    assert "FastMCP 2.14 generates a `uv run` configuration" in readme


def test_public_performance_claims_match_final_benchmark_evidence() -> None:
    readme = (ROOT / "README.md").read_text()

    assert "**F1-Score**: 0.75-0.85" not in readme
    assert "**Solved Rate**: 10-25%" not in readme
    assert "**Large sequences** (200-500 nt): 5-15 seconds" not in readme
    for measured_value in (
        "0.6938",
        "0.5660",
        "0.5510",
        "27.804",
        "82.7 seconds",
        "2,277 seconds",
        "3,521 seconds",
    ):
        assert measured_value in readme


def test_generated_artifacts_are_ignored_by_tracked_gitignore() -> None:
    ignore_rules = (ROOT / ".gitignore").read_text()

    for pattern in (
        "/outputs/",
        "/examples/models/RNAformer_32M_state_dict_*.pth",
        "/examples/models/RNAformer_32M_config_*.yml",
        "/examples/data/test_sets.plk",
        "/env.*/",
    ):
        assert pattern in ignore_rules
