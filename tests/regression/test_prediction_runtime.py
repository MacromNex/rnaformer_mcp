"""Regression tests for the shared RNAformer prediction runtime."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


pytestmark = pytest.mark.filterwarnings(
    "ignore:TypedStorage is deprecated:UserWarning"
)

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "repo" / "RNAformer"
SCRIPTS = ROOT / "scripts"
MODELS = ROOT / "examples" / "models"

for path in (REPO, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


SEQUENCE = "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUU"
MODEL_CASES = [
    ("biophysical", False),
    ("bprna", False),
    ("intra_family_finetuned", True),
    ("inter_family_finetuned", True),
]


def runtime_module():
    """Import lazily so the baseline RED is reported per test."""
    return importlib.import_module("rnaformer_runtime")


def model_paths(model_name: str) -> tuple[Path, Path]:
    return (
        MODELS / f"RNAformer_32M_config_{model_name}.yml",
        MODELS / f"RNAformer_32M_state_dict_{model_name}.pth",
    )


def load_upstream_model(
    config_path: Path,
    weights_path: Path,
    device: str,
    cycling_steps: int,
):
    """Load a model with the audited upstream CLI semantics, independently."""
    from RNAformer.model.RNAformer import RiboFormer
    from RNAformer.utils.configuration import Config
    from infer_RNAformer import insert_lora_layer

    config = Config(config_file=str(config_path))
    if cycling_steps:
        config.RNAformer.cycling = cycling_steps

    model = RiboFormer(config.RNAformer)
    if getattr(config, "lora", False):
        model = insert_lora_layer(model, config)

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.float().to(device).eval()


def upstream_probabilities(model, sequence: str, device: str) -> np.ndarray:
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3, "N": 4}
    src = torch.tensor(
        [[mapping[base] for base in sequence]],
        dtype=torch.long,
        device=device,
    )
    src_len = torch.tensor([len(sequence)], dtype=torch.long, device=device)
    pdb_sample = torch.tensor([[1.0]], dtype=torch.float32, device=device)

    with torch.no_grad():
        logits, _ = model(src, src_len, pdb_sample)
        probabilities = torch.sigmoid(logits[0, :, :, -1])
    return probabilities.float().cpu().numpy()


def canonical_pairs(
    probabilities: np.ndarray,
    threshold: float,
) -> tuple[list[tuple[int, int]], list[float]]:
    canonical = np.maximum(probabilities, probabilities.T)
    pair_confidences = []
    for i in range(canonical.shape[0]):
        for j in range(i + 1, canonical.shape[1]):
            confidence = float(canonical[i, j])
            if confidence > threshold:
                pair_confidences.append(((i, j), confidence))

    pair_confidences.sort(key=lambda item: (-item[1], item[0]))
    return (
        [pair for pair, _ in pair_confidences],
        [confidence for _, confidence in pair_confidences],
    )


def assert_legal_structure(pairs: list[tuple[int, int]]) -> None:
    used = set()
    for i, j in pairs:
        assert 0 <= i < j
        assert i not in used
        assert j not in used
        used.update((i, j))

    for index, (i, j) in enumerate(pairs):
        for k, length in pairs[index + 1 :]:
            crossing = (i < k < j < length) or (k < i < length < j)
            assert not crossing, f"crossing pairs: {(i, j)} and {(k, length)}"


@pytest.mark.parametrize(("model_name", "expects_lora"), MODEL_CASES)
def test_all_four_official_models_load(
    model_name: str,
    expects_lora: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_module()
    config_path, weights_path = model_paths(model_name)
    real_torch_load = torch.load
    load_calls = []

    def checked_torch_load(*args, **kwargs):
        load_calls.append(kwargs.copy())
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_torch_load)

    model, config, device = runtime.load_model(
        config_path,
        weights_path,
        device="cpu",
        cycling_steps=6,
    )

    assert device == "cpu"
    assert config.RNAformer.model_dim == 256
    assert next(model.parameters()).dtype == torch.float32
    has_lora = any(key.endswith("lora_A") for key in model.state_dict())
    assert has_lora is expects_lora
    assert load_calls
    assert load_calls[-1]["weights_only"] is True


def test_canonical_probability_matrix_uses_last_channel_and_pair_mask() -> None:
    runtime = runtime_module()
    logits = torch.full((1, 4, 4, 2), -8.0)
    logits[..., 0] = 8.0
    logits[0, 3, 1, 1] = 4.0
    logits[0, 1, 3, 1] = -4.0
    logits[0, 0, 3, :] = 8.0
    logits[0, 3, 0, :] = 8.0

    pair_mask = torch.zeros((1, 4, 4), dtype=torch.bool)
    pair_mask[0, 0, 3] = True
    pair_mask[0, 3, 0] = True

    probabilities = runtime.compute_probability_matrix(logits, pair_mask)
    expected = torch.sigmoid(torch.tensor(4.0))

    assert probabilities.shape == (4, 4)
    assert probabilities[1, 3].item() == pytest.approx(expected.item())
    assert probabilities[3, 1].item() == pytest.approx(expected.item())
    assert probabilities[0, 3].item() == 0.0
    assert probabilities[3, 0].item() == 0.0
    assert torch.count_nonzero(torch.diagonal(probabilities)) == 0

    matrix_pairs, confidence_scores = runtime.extract_matrix_pairs(
        probabilities,
        threshold=0.9,
    )
    assert matrix_pairs == [(1, 3)]
    assert confidence_scores == pytest.approx([expected.item()])


def test_asymmetric_pair_mask_is_applied_to_both_orientations() -> None:
    runtime = runtime_module()
    logits = torch.full((1, 4, 4, 2), -8.0)
    logits[0, 1, 3, 1] = 4.0
    logits[0, 3, 1, 1] = 4.0

    pair_mask = torch.zeros((1, 4, 4), dtype=torch.bool)
    pair_mask[0, 1, 3] = True

    probabilities = runtime.compute_probability_matrix(logits, pair_mask)

    assert probabilities[1, 3].item() == 0.0
    assert probabilities[3, 1].item() == 0.0
    assert runtime.extract_matrix_pairs(probabilities, threshold=0.9) == ([], [])


def test_decoder_greedily_rejects_duplicate_bases_and_crossings() -> None:
    runtime = runtime_module()
    pairs = [(0, 4), (1, 5), (2, 3), (4, 6), (1, 4), (7, 8)]
    scores = [0.9, 0.8, 0.85, 0.7, 0.6, 0.75]

    decoded_pairs, decoded_scores = runtime.decode_noncrossing_pairs(
        pairs,
        scores,
    )

    assert decoded_pairs == [(0, 4), (2, 3), (7, 8)]
    assert decoded_scores == pytest.approx([0.9, 0.85, 0.75])


def test_decoder_breaks_equal_confidence_ties_by_pair_indices() -> None:
    runtime = runtime_module()

    decoded_pairs, decoded_scores = runtime.decode_noncrossing_pairs(
        [(3, 4), (1, 2), (0, 5)],
        [0.8, 0.8, 0.8],
    )

    assert decoded_pairs == [(0, 5), (1, 2), (3, 4)]
    assert decoded_scores == pytest.approx([0.8, 0.8, 0.8])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_biophysical_script_prediction_matches_upstream_on_cuda() -> None:
    runtime = runtime_module()
    script = importlib.import_module("rna_structure_predict")
    config_path, weights_path = model_paths("biophysical")

    upstream_model = load_upstream_model(
        config_path,
        weights_path,
        device="cuda",
        cycling_steps=6,
    )
    upstream_probs = upstream_probabilities(upstream_model, SEQUENCE, "cuda")
    canonical_upstream = np.maximum(upstream_probs, upstream_probs.T)
    np.fill_diagonal(canonical_upstream, 0.0)
    expected_pairs, expected_scores = canonical_pairs(upstream_probs, 0.5)
    del upstream_model

    response = script.run_rna_structure_predict(
        SEQUENCE,
        config={
            "model_path": str(weights_path),
            "config_path": str(config_path),
            "device": "cuda",
            "cycling_steps": 6,
            "confidence_threshold": 0.5,
        },
    )
    result = response["result"]

    assert result["matrix_pairs"] == expected_pairs
    assert result["matrix_confidence_scores"] == pytest.approx(expected_scores)
    assert result["raw_total_pairs"] == len(expected_pairs)
    assert result["decode_strategy"] == "greedy_noncrossing"
    assert result["cycling_applied"] == 6
    assert result["device"] == "cuda"
    assert_legal_structure(result["base_pairs"])
    assert result["total_pairs"] == len(result["base_pairs"])
    assert response["metadata"]["raw_total_pairs"] == len(expected_pairs)
    assert response["metadata"]["decode_strategy"] == "greedy_noncrossing"
    assert response["metadata"]["cycling_applied"] == 6

    runtime_model, _, runtime_device = runtime.load_model(
        config_path,
        weights_path,
        device="cuda",
        cycling_steps=6,
    )
    runtime_matrix = runtime.predict_probability_matrix(
        runtime_model,
        SEQUENCE,
        runtime_device,
        cycling_steps=6,
    )
    np.testing.assert_allclose(
        runtime_matrix,
        canonical_upstream,
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_intra_lora_retains_lower_only_pairs_and_decodes_legal_structure() -> None:
    runtime = runtime_module()
    config_path, weights_path = model_paths("intra_family_finetuned")
    model, config, device = runtime.load_model(
        config_path,
        weights_path,
        device="cuda",
        cycling_steps=6,
    )

    assert device == "cuda"
    assert next(model.parameters()).dtype == torch.float32
    assert any(key.endswith("lora_A") for key in model.state_dict())

    result = runtime.predict_structure(
        model,
        config,
        SEQUENCE,
        device=device,
        confidence_threshold=0.5,
        cycling_steps=6,
    )

    assert result["raw_total_pairs"] == 16
    assert (12, 22) in result["matrix_pairs"]
    assert (29, 38) in result["matrix_pairs"]
    assert result["raw_total_pairs"] == len(result["matrix_pairs"])
    assert len(result["matrix_confidence_scores"]) == len(result["matrix_pairs"])
    expected_order = sorted(
        zip(result["matrix_pairs"], result["matrix_confidence_scores"]),
        key=lambda item: (-item[1], item[0]),
    )
    assert list(zip(result["matrix_pairs"], result["matrix_confidence_scores"])) == (
        expected_order
    )

    assert result["decode_strategy"] == "greedy_noncrossing"
    assert result["cycling_applied"] == 6
    assert_legal_structure(result["base_pairs"])
    assert result["total_pairs"] == len(result["base_pairs"])
    matrix_confidence = dict(
        zip(result["matrix_pairs"], result["matrix_confidence_scores"])
    )
    for pair, confidence in zip(
        result["base_pairs"],
        result["confidence_scores"],
    ):
        assert pair in matrix_confidence
        assert confidence == pytest.approx(matrix_confidence[pair])
