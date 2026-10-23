"""Regression tests for the RNAformer input contract."""

from __future__ import annotations

import hashlib
import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


pytestmark = pytest.mark.filterwarnings(
    "ignore:TypedStorage is deprecated:UserWarning"
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MODELS = ROOT / "models"
EXAMPLE_MODELS = ROOT / "examples" / "models"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def runtime_module():
    return importlib.import_module("rnaformer_runtime")


def script_module(name: str):
    return importlib.import_module(name)


def prediction_result(sequence: str, *, cycling_steps: int = 0) -> dict:
    return {
        "sequence": sequence,
        "sequence_length": len(sequence),
        "cycling_steps": cycling_steps,
        "cycling_applied": cycling_steps,
        "device": "cpu",
        "threshold": 0.5,
        "base_pairs": [],
        "confidence_scores": [],
        "matrix_pairs": [],
        "matrix_confidence_scores": [],
        "raw_total_pairs": 0,
        "total_pairs": 0,
        "decode_strategy": "greedy_noncrossing",
    }


def fake_prediction_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str]]:
    runtime = runtime_module()
    loaded_sequences: list[str] = []
    predicted_sequences: list[str] = []

    def fake_load_model(*args, **kwargs):
        loaded_sequences.append(str(args[0]))
        return object(), object(), kwargs.get("device", "cpu")

    def fake_predict_structure(model, config, sequence, **kwargs):
        predicted_sequences.append(sequence)
        return prediction_result(sequence, cycling_steps=kwargs["cycling_steps"])

    monkeypatch.setattr(runtime, "load_model", fake_load_model)
    monkeypatch.setattr(runtime, "predict_structure", fake_predict_structure)
    return loaded_sequences, predicted_sequences


def prediction_config(tmp_path: Path, **overrides) -> dict:
    weights_path = tmp_path / "weights.pth"
    weights_path.touch()
    return {
        "model_path": str(weights_path),
        "config_path": str(MODELS / "RNAformer_32M_config_bprna.yml"),
        **overrides,
    }


def test_sequence_over_model_max_len_is_rejected_before_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="501.*490|490.*501"):
        script.run_rna_structure_predict(
            "A" * 501,
            config=prediction_config(tmp_path),
        )

    assert loaded_sequences == []


def test_empty_sequence_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="(?i)empty"):
        script.run_rna_structure_predict(
            "",
            config=prediction_config(tmp_path),
        )

    assert loaded_sequences == []


@pytest.mark.parametrize("device", ["mps", "tpu", ""])
def test_invalid_device_is_rejected(
    device: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="device"):
        script.run_rna_structure_predict(
            "ACGU",
            config=prediction_config(tmp_path, device=device),
        )

    assert loaded_sequences == []


def test_requested_cuda_must_be_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_module()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="cuda"):
        runtime.resolve_device("cuda")


@pytest.mark.parametrize("threshold", [math.nan, -0.01, 1.01])
def test_invalid_threshold_is_rejected_before_model_load(
    threshold: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="threshold"):
        script.run_rna_structure_predict(
            "ACGU",
            config=prediction_config(
                tmp_path,
                confidence_threshold=threshold,
            ),
        )

    assert loaded_sequences == []


@pytest.mark.parametrize("cycling_steps", [-1, 33])
def test_out_of_range_cycling_is_rejected_before_model_load(
    cycling_steps: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="cycling"):
        script.run_rna_structure_predict(
            "ACGU",
            config=prediction_config(
                tmp_path,
                cycling_steps=cycling_steps,
            ),
        )

    assert loaded_sequences == []


def test_fractional_cycling_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="cycling"):
        script.run_rna_structure_predict(
            "ACGU",
            config=prediction_config(tmp_path, cycling_steps=1.5),
        )

    assert loaded_sequences == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"device": "mps"},
        {"confidence_threshold": math.nan},
        {"confidence_threshold": 1.01},
        {"cycling_steps": -1},
        {"cycling_steps": 33},
    ],
)
def test_evaluate_rejects_invalid_runtime_parameters_before_model_load(
    overrides: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_module()
    script = script_module("rna_model_evaluate")
    loaded = []

    def fail_if_loaded(*args, **kwargs):
        loaded.append(True)
        raise AssertionError("model load should not run")

    monkeypatch.setattr(runtime, "load_model", fail_if_loaded)

    with pytest.raises(ValueError):
        script.run_rna_model_evaluate(
            "synthetic",
            config=prediction_config(tmp_path, **overrides),
        )

    assert loaded == []


def test_production_loader_excludes_oversize_official_rows_using_real_max_len(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_module()
    script = script_module("rna_model_evaluate")
    manager = importlib.import_module("rna_model_manager")
    fixture_dir = tmp_path / "data"
    fixture_dir.mkdir()
    fixture_path = fixture_dir / "test_sets.plk"
    frame = pd.DataFrame(
        [
            {
                "sequence": list("ACGU"),
                "pos1id": [],
                "pos2id": [],
                "is_pdb": False,
                "Id": "supported",
            },
            {
                "sequence": ["A"] * 501,
                "pos1id": [],
                "pos2id": [],
                "is_pdb": False,
                "Id": "too-long",
            },
        ]
    )
    pd.to_pickle({"bprna_ts0": frame}, fixture_path)
    monkeypatch.setitem(
        manager.DATASETS_INFO["test_sets"],
        "size_bytes",
        fixture_path.stat().st_size,
    )
    monkeypatch.setitem(
        manager.DATASETS_INFO["test_sets"],
        "sha256",
        hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
    )
    model_config = runtime.load_model_config(
        MODELS / "RNAformer_32M_config_bprna.yml"
    )

    test_sets, fixture_metadata = script.load_official_test_sets(fixture_dir)
    dataset = script.load_evaluation_dataset(
        "bprna_ts0",
        test_sets,
        model_config,
        source_file=fixture_metadata["source_file"],
    )

    assert model_config.RNAformer.max_len == 490
    assert dataset["source_count"] == 2
    assert [sample["sample_id"] for sample in dataset["samples"]] == [
        "supported"
    ]
    assert dataset["excluded_sample_ids"] == ["too-long"]
    assert dataset["exclusions"][0]["reason"] == (
        "sequence length 501 exceeds model max_len 490"
    )


def test_dna_t_is_normalized_when_auto_conversion_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    _, predicted_sequences = fake_prediction_backend(monkeypatch)

    response = script.run_rna_structure_predict(
        "ACGT",
        config=prediction_config(tmp_path, auto_convert_dna=True),
    )

    assert predicted_sequences == ["ACGU"]
    assert response["result"]["sequence"] == "ACGU"
    assert response["metadata"]["input_sequence"] == "ACGU"


def test_dna_t_is_rejected_when_auto_conversion_is_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    loaded_sequences, _ = fake_prediction_backend(monkeypatch)

    with pytest.raises(ValueError, match="Invalid characters"):
        script.run_rna_structure_predict(
            "ACGT",
            config=prediction_config(tmp_path, auto_convert_dna=False),
        )

    assert loaded_sequences == []


@pytest.mark.parametrize(
    ("requested_cycles", "configured_cycles", "expected_cycles"),
    [(0, 6, 6), (3, 6, 3)],
)
def test_cycling_zero_uses_config_and_positive_value_updates_model(
    requested_cycles: int,
    configured_cycles: int,
    expected_cycles: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_module()

    class FakeModel:
        def __init__(self, config):
            self.cycling = bool(config.cycling)
            if self.cycling:
                self.cycle_steps = config.cycling

        def load_state_dict(self, state_dict, strict=True):
            return None

        def float(self):
            return self

        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeRiboFormer(FakeModel):
        pass

    def fake_repo_modules():
        class FakeConfig:
            def __init__(self, config_file):
                self.lora = False
                self.RNAformer = SimpleNamespace(
                    cycling=configured_cycles,
                    max_len=500,
                )

        return FakeConfig, FakeRiboFormer

    monkeypatch.setattr(runtime, "_repo_modules", fake_repo_modules)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})

    model, _, _ = runtime.load_model(
        "config.yml",
        "weights.pth",
        device="cpu",
        cycling_steps=requested_cycles,
    )

    assert runtime.applied_cycling_steps(model) == expected_cycles


def test_real_intra_checkpoint_loads_with_explicit_zero_cycles() -> None:
    runtime = runtime_module()

    model, _, device = runtime.load_model(
        EXAMPLE_MODELS / "RNAformer_32M_config_intra_family_finetuned.yml",
        EXAMPLE_MODELS
        / "RNAformer_32M_state_dict_intra_family_finetuned.pth",
        device="cpu",
        cycling_steps=0,
    )

    assert device == "cpu"
    assert model.cycling is False
    assert runtime.applied_cycling_steps(model) == 0
    assert "recycle_pair_norm.weight" in model.state_dict()


def test_predict_cli_forwards_explicit_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_structure_predict")
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "result": prediction_result("ACGU"),
            "output_file": None,
        }

    monkeypatch.setattr(script, "run_rna_structure_predict", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rna_structure_predict.py",
            "--input",
            "ACGU",
            "--cycling",
            "0",
            "--threshold",
            "0",
        ],
    )

    assert script.main() == 0
    assert captured["cycling_steps"] == 0
    assert captured["confidence_threshold"] == 0.0


def test_evaluate_cli_forwards_explicit_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = script_module("rna_model_evaluate")
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "result": {
                "total_datasets": 1,
                "device_used": "cpu",
                "evaluation_time_seconds": 0.0,
                "dataset_results": {},
            },
            "output_file": None,
        }

    monkeypatch.setattr(script, "run_rna_model_evaluate", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rna_model_evaluate.py",
            "--input",
            "synthetic",
            "--cycling",
            "0",
            "--threshold",
            "0",
        ],
    )

    assert script.main() == 0
    assert captured["cycling_steps"] == 0
    assert captured["confidence_threshold"] == 0.0
