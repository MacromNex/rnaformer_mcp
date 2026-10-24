"""Regression tests for evaluation against the official RNAformer test sets."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytestmark = pytest.mark.filterwarnings(
    "ignore:TypedStorage is deprecated:UserWarning"
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def script_module():
    return importlib.import_module("rna_model_evaluate")


def model_manager_module():
    return importlib.import_module("rna_model_manager")


def official_row(
    sample_id: str,
    sequence: list[str],
    pos1id: list[int],
    pos2id: list[int],
    dataset: str,
    *,
    is_pdb: bool,
) -> dict:
    return {
        "sequence": sequence,
        "structure": ["." for _ in sequence],
        "pos1id": pos1id,
        "pos2id": pos2id,
        "pk": [0] * len(pos1id),
        "msa_id": sample_id,
        "set": dataset,
        "is_pdb": is_pdb,
        "has_pk": False,
        "has_multiplet": False,
        "has_nc": False,
        "has_msa": False,
        "family": "fixture",
        "Id": sample_id,
    }


def write_official_fixture(
    tmp_path: Path,
    rows_by_dataset: dict[str, list[dict]],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Write a tiny pickle using the official DataFrame/column layout."""
    fixture = {
        dataset: pd.DataFrame(rows)
        for dataset, rows in rows_by_dataset.items()
    }
    fixture_path = tmp_path / "test_sets.plk"
    pd.to_pickle(fixture, fixture_path)

    manager = model_manager_module()
    payload = fixture_path.read_bytes()
    dataset_info = manager.DATASETS_INFO["test_sets"]
    monkeypatch.setitem(dataset_info, "size_bytes", len(payload))
    monkeypatch.setitem(
        dataset_info,
        "sha256",
        hashlib.sha256(payload).hexdigest(),
    )
    return fixture_path


def evaluation_config(tmp_path: Path, data_dir: Path, **overrides) -> dict:
    model_path = tmp_path / "model.pth"
    config_path = tmp_path / "model.yml"
    model_path.touch()
    config_path.touch()
    return {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "data_dir": str(data_dir),
        "device": "cpu",
        "cycling_steps": 0,
        **overrides,
    }


def fake_evaluation_runtime(
    monkeypatch: pytest.MonkeyPatch,
    matrix_for_sequence=None,
    max_len: int = 100,
) -> list[dict]:
    script = script_module()
    runtime = script.rnaformer_runtime
    calls: list[dict] = []
    model_config = type("Config", (), {})()
    model_config.RNAformer = type("ModelConfig", (), {"max_len": max_len})()

    def default_matrix(sequence: str) -> np.ndarray:
        return np.zeros((len(sequence), len(sequence)), dtype=float)

    matrix_for_sequence = matrix_for_sequence or default_matrix

    def fake_predict(
        model,
        sequence,
        device,
        cycling_steps=None,
        is_pdb=None,
    ):
        calls.append(
            {
                "model": model,
                "sequence": sequence,
                "device": device,
                "cycling_steps": cycling_steps,
                "is_pdb": is_pdb,
            }
        )
        return np.asarray(matrix_for_sequence(sequence), dtype=float)

    monkeypatch.setattr(
        runtime,
        "load_model_config",
        lambda config_path: model_config,
    )
    monkeypatch.setattr(
        runtime,
        "load_model",
        lambda *args, **kwargs: (object(), model_config, "cpu"),
    )
    monkeypatch.setattr(
        runtime,
        "predict_probability_matrix",
        fake_predict,
    )
    return calls


def test_evaluation_uses_official_fixture_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            "pdb_ts1": [
                official_row(
                    "pdb-1",
                    ["A", "C", "G", "U"],
                    [0],
                    [3],
                    "pdb_ts1",
                    is_pdb=True,
                ),
                official_row(
                    "pdb-2",
                    ["A", "A", "A", "A"],
                    [],
                    [],
                    "pdb_ts1",
                    is_pdb=True,
                ),
            ]
        },
        monkeypatch,
    )
    calls = fake_evaluation_runtime(monkeypatch)
    script = script_module()

    response = script.run_rna_model_evaluate(
        "pdb_ts1",
        config=evaluation_config(tmp_path, fixture_path.parent),
    )
    dataset_result = response["result"]["dataset_results"]["pdb_ts1"]

    assert dataset_result["dataset"] == "pdb_ts1"
    assert dataset_result["source_file"] == str(fixture_path.resolve())
    assert dataset_result["sample_ids"] == ["pdb-1", "pdb-2"]
    assert dataset_result["sample_count"] == 2
    assert dataset_result["processed_samples"] == 2
    assert [sample["sample_id"] for sample in dataset_result["sample_results"]] == [
        "pdb-1",
        "pdb-2",
    ]
    assert [sample["is_pdb"] for sample in dataset_result["sample_results"]] == [
        True,
        True,
    ]
    assert [call["sequence"] for call in calls] == ["ACGU", "AAAA"]
    assert [call["is_pdb"] for call in calls] == [True, True]
    assert dataset_result["overall_metrics"]["solved_rate"] == pytest.approx(0.5)
    assert "mock" not in json.dumps(response["result"]).lower()
    assert not hasattr(script, "create_mock_test_data")


@pytest.mark.parametrize(
    ("requested_dataset", "fixture_dataset"),
    [("synthetic", "synthetic_test"), ("bprna", "bprna_ts0")],
)
def test_evaluation_maps_public_dataset_aliases(
    requested_dataset: str,
    fixture_dataset: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            fixture_dataset: [
                official_row(
                    f"{fixture_dataset}-sample",
                    ["A", "C", "G", "U"],
                    [],
                    [],
                    fixture_dataset,
                    is_pdb=False,
                )
            ]
        },
        monkeypatch,
    )
    calls = fake_evaluation_runtime(monkeypatch)
    script = script_module()

    response = script.run_rna_model_evaluate(
        requested_dataset,
        config=evaluation_config(tmp_path, fixture_path.parent),
    )

    assert list(response["result"]["dataset_results"]) == [fixture_dataset]
    result = response["result"]["dataset_results"][fixture_dataset]
    assert result["requested_dataset"] == requested_dataset
    assert result["sample_ids"] == [f"{fixture_dataset}-sample"]
    assert calls[0]["is_pdb"] is False


def test_evaluation_excludes_over_max_len_rows_with_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            "bprna_ts0": [
                official_row(
                    "short-1",
                    ["A", "C", "G", "U"],
                    [],
                    [],
                    "bprna_ts0",
                    is_pdb=False,
                ),
                official_row(
                    "too-long",
                    ["A"] * 501,
                    [],
                    [],
                    "bprna_ts0",
                    is_pdb=False,
                ),
                official_row(
                    "short-2",
                    ["U", "G", "C", "A"],
                    [],
                    [],
                    "bprna_ts0",
                    is_pdb=False,
                ),
            ]
        },
        monkeypatch,
    )
    calls = fake_evaluation_runtime(monkeypatch, max_len=490)
    script = script_module()

    response = script.run_rna_model_evaluate(
        "bprna",
        config=evaluation_config(tmp_path, fixture_path.parent),
    )
    result = response["result"]["dataset_results"]["bprna_ts0"]

    assert [call["sequence"] for call in calls] == ["ACGU", "UGCA"]
    assert result["source_count"] == 3
    assert result["processed_count"] == 2
    assert result["processed_samples"] == 2
    assert result["excluded_count"] == 1
    assert result["excluded_sample_ids"] == ["too-long"]
    assert result["exclusions"] == [
        {
            "sample_id": "too-long",
            "sequence_length": 501,
            "max_len": 490,
            "reason": "sequence length 501 exceeds model max_len 490",
        }
    ]


def test_nested_config_controls_data_dir_and_sample_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            "pdb_ts1": [
                official_row(
                    f"pdb-{index}",
                    ["A", "C", "G", "U"],
                    [],
                    [],
                    "pdb_ts1",
                    is_pdb=True,
                )
                for index in range(3)
            ]
        },
        monkeypatch,
    )
    calls = fake_evaluation_runtime(monkeypatch)
    script = script_module()
    flat_config = evaluation_config(tmp_path, fixture_path.parent)
    nested_config = {
        "model": {
            "path": flat_config["model_path"],
            "config_path": flat_config["config_path"],
            "device": "cpu",
        },
        "evaluation": {
            "cycling_steps": 0,
            "confidence_threshold": 0.5,
            "max_samples_per_dataset": 2,
        },
        "datasets": {
            "test_data_dir": str(fixture_path.parent),
        },
    }

    response = script.run_rna_model_evaluate(
        "pdb_ts1",
        config=nested_config,
    )
    result = response["result"]["dataset_results"]["pdb_ts1"]

    assert [call["sequence"] for call in calls] == ["ACGU", "ACGU"]
    assert result["sample_ids"] == ["pdb-0", "pdb-1"]
    assert result["source_count"] == 3
    assert result["processed_count"] == 2
    assert result["sample_limit"] == 2
    assert result["limit_skipped_count"] == 1
    assert response["result"]["model_config"]["data_dir"] == str(
        fixture_path.parent
    )
    assert response["result"]["model_config"]["max_samples_per_dataset"] == 2


def test_shipped_evaluation_config_normalizes_documented_keys() -> None:
    script = script_module()
    shipped_config = json.loads(
        (ROOT / "configs" / "rna_model_evaluate_config.json").read_text()
    )

    normalized = script.normalize_evaluation_config(shipped_config)

    assert normalized["model_path"] == (
        "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth"
    )
    assert normalized["config_path"] == (
        "examples/models/RNAformer_32M_config_intra_family_finetuned.yml"
    )
    assert normalized["data_dir"] == "examples/data"
    assert normalized["test_sets_file"] == "test_sets.plk"
    assert normalized["max_samples_per_dataset"] == 100


def test_evaluation_all_uses_the_four_official_pdb_sets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdb_sets = ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
    fixture_path = write_official_fixture(
        tmp_path,
        {
            dataset: [
                official_row(
                    f"{dataset}-sample",
                    ["A", "C", "G", "U"],
                    [],
                    [],
                    dataset,
                    is_pdb=True,
                )
            ]
            for dataset in pdb_sets
        },
        monkeypatch,
    )
    fake_evaluation_runtime(monkeypatch)
    script = script_module()

    response = script.run_rna_model_evaluate(
        "all",
        config=evaluation_config(tmp_path, fixture_path.parent),
    )

    assert list(response["result"]["dataset_results"]) == pdb_sets


def test_evaluation_builds_symmetric_target_from_official_positions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            "pdb_ts1": [
                official_row(
                    "pdb-1",
                    ["A", "C", "G", "U"],
                    [0],
                    [3],
                    "pdb_ts1",
                    is_pdb=True,
                )
            ]
        },
        monkeypatch,
    )
    fake_evaluation_runtime(monkeypatch)
    script = script_module()
    captured_targets: list[np.ndarray] = []
    real_calculate_metrics = script.calculate_metrics

    def capture_target(predicted, target):
        captured_targets.append(np.array(target, copy=True))
        return real_calculate_metrics(predicted, target)

    monkeypatch.setattr(script, "calculate_metrics", capture_target)

    script.run_rna_model_evaluate(
        "pdb_ts1",
        config=evaluation_config(tmp_path, fixture_path.parent),
    )

    assert len(captured_targets) == 1
    assert captured_targets[0][0, 3] == 1
    assert captured_targets[0][3, 0] == 1
    np.testing.assert_array_equal(
        captured_targets[0],
        captured_targets[0].T,
    )


def test_invalid_fixture_is_rejected_before_pickle_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_dir = tmp_path / "data"
    fixture_dir.mkdir()
    fixture_path = fixture_dir / "test_sets.plk"
    fixture_path.write_bytes(b"not-the-official-fixture")
    fake_evaluation_runtime(monkeypatch)
    script = script_module()
    pickle_calls: list[Path] = []
    monkeypatch.setattr(
        script,
        "pd",
        type(
            "PandasProbe",
            (),
            {
                "read_pickle": staticmethod(
                    lambda path: pickle_calls.append(Path(path)) or {}
                )
            },
        )(),
        raising=False,
    )

    with pytest.raises(ValueError, match="test_sets\\.plk"):
        script.run_rna_model_evaluate(
            "pdb_ts1",
            config=evaluation_config(tmp_path, fixture_dir),
        )

    assert pickle_calls == []


def test_evaluation_output_records_real_fixture_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = write_official_fixture(
        tmp_path,
        {
            "pdb_ts1": [
                official_row(
                    "pdb-1",
                    ["A", "C", "G", "U"],
                    [0],
                    [3],
                    "pdb_ts1",
                    is_pdb=True,
                )
            ]
        },
        monkeypatch,
    )
    fake_evaluation_runtime(monkeypatch)
    script = script_module()
    monkeypatch.setenv("RNAFORMER_OUTPUT_ROOT", str(tmp_path / "outputs"))

    response = script.run_rna_model_evaluate(
        "pdb_ts1",
        output_file="evaluation/result.json",
        config=evaluation_config(tmp_path, fixture_path.parent),
    )

    output_path = Path(response["output_file"])
    assert output_path == (
        tmp_path / "outputs" / "evaluation" / "result.json"
    ).resolve()
    payload = json.loads(output_path.read_text())
    dataset_result = payload["result"]["dataset_results"]["pdb_ts1"]
    assert payload["result"]["source_file"] == str(fixture_path.resolve())
    assert dataset_result["source_file"] == str(fixture_path.resolve())
    assert dataset_result["sample_ids"] == ["pdb-1"]
    assert "mock" not in output_path.read_text().lower()


def test_calculate_metrics_uses_full_matrix_confusion_counts() -> None:
    script = script_module()
    target = np.array(
        [
            [0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ]
    )
    predicted = np.array(
        [
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ]
    )

    metrics = script.calculate_metrics(predicted, target)

    assert metrics["tp"] == 2
    assert metrics["tn"] == 12
    assert metrics["fp"] == 0
    assert metrics["fn"] == 2
    assert metrics["accuracy"] == pytest.approx(14 / 16)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(2 / 3)
    assert metrics["solved"] == 0
    assert script.calculate_metrics(target, target)["solved"] == 1


def test_metrics_from_large_counts_do_not_overflow_sqrt() -> None:
    script = script_module()

    metrics = script._metrics_from_counts(500_000, 500_000, 500_000, 500_000)
    nonzero_metrics = script._metrics_from_counts(
        600_000,
        1_000_000,
        500_000,
        500_000,
    )

    assert metrics["mcc"] == 0.0
    assert metrics["accuracy"] == 0.5
    assert nonzero_metrics["mcc"] == pytest.approx(0.21212121212121213)


def test_aggregate_metrics_averages_samples_and_uses_exact_solved_rate() -> None:
    script = script_module()
    sample_results = [
        {
            "tp": 1,
            "tn": 8,
            "fp": 1,
            "fn": 2,
            "accuracy": 0.75,
            "precision": 0.5,
            "recall": 1 / 3,
            "f1_score": 0.4,
            "f1": 0.4,
            "mcc": 0.2,
            "solved": 0,
        },
        {
            "tp": 2,
            "tn": 6,
            "fp": 0,
            "fn": 4,
            "accuracy": 2 / 3,
            "precision": 1.0,
            "recall": 1 / 3,
            "f1_score": 0.5,
            "f1": 0.5,
            "mcc": 0.4,
            "solved": 1,
        },
    ]

    overall = script.aggregate_metrics(sample_results)

    assert overall["accuracy"] == pytest.approx((0.75 + 2 / 3) / 2)
    assert overall["precision"] == pytest.approx(0.75)
    assert overall["recall"] == pytest.approx(1 / 3)
    assert overall["f1_score"] == pytest.approx(0.45)
    assert overall["mcc"] == pytest.approx(0.3)
    assert overall["total_tp"] == 3
    assert overall["total_tn"] == 14
    assert overall["total_fp"] == 1
    assert overall["total_fn"] == 6
    assert overall["solved_count"] == 1
    assert overall["solved_rate"] == pytest.approx(0.5)
