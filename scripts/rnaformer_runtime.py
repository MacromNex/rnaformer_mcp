"""Shared model loading and prediction logic for RNAformer tools and examples."""

from __future__ import annotations

import copy
import math
import numbers
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


DECODE_STRATEGY = "greedy_noncrossing"
SEQ_VOCAB = ("A", "C", "G", "U", "N")
SEQ_TO_INDEX = {base: index for index, base in enumerate(SEQ_VOCAB)}
VALID_DEVICES = ("auto", "cpu", "cuda")
MAX_CYCLING_STEPS = 32


def _repo_modules():
    repo_path = Path(__file__).resolve().parent.parent / "repo" / "RNAformer"
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from RNAformer.model.RNAformer import RiboFormer
    from RNAformer.utils.configuration import Config

    return Config, RiboFormer


def resolve_device(device: str) -> str:
    """Validate and resolve the requested execution device."""
    if device not in VALID_DEVICES:
        raise ValueError(
            f"Invalid device {device!r}; expected one of {', '.join(VALID_DEVICES)}."
        )
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device 'cuda' is not available.")
    return device


def validate_threshold(threshold: float) -> float:
    """Return a finite confidence threshold in the inclusive unit interval."""
    if isinstance(threshold, bool):
        raise ValueError("threshold must be a finite number in [0, 1].")
    try:
        value = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("threshold must be a finite number in [0, 1].") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be a finite number in [0, 1].")
    return value


def validate_cycling_steps(cycling_steps: int) -> int:
    """Return an integer cycle count in the supported inclusive range."""
    if (
        isinstance(cycling_steps, bool)
        or not isinstance(cycling_steps, numbers.Integral)
    ):
        raise ValueError(
            f"cycling_steps must be an integer in [0, {MAX_CYCLING_STEPS}]."
        )
    value = int(cycling_steps)
    if not 0 <= value <= MAX_CYCLING_STEPS:
        raise ValueError(
            f"cycling_steps must be an integer in [0, {MAX_CYCLING_STEPS}]."
        )
    return value


def validate_sequence(
    sequence: str,
    config,
    auto_convert_dna: bool = False,
) -> str:
    """Validate against model limits and return the normalized RNA sequence."""
    if not isinstance(sequence, str):
        raise ValueError("sequence must be a string.")
    if not sequence:
        raise ValueError("Empty sequence provided.")

    normalized = sequence.upper()
    if auto_convert_dna:
        normalized = normalized.replace("T", "U")

    rnaformer_config = getattr(config, "RNAformer", config)
    max_len = getattr(rnaformer_config, "max_len", None)
    if (
        isinstance(max_len, bool)
        or not isinstance(max_len, numbers.Integral)
        or max_len < 0
    ):
        raise ValueError("Model config must define a nonnegative integer max_len.")
    if len(normalized) > int(max_len):
        raise ValueError(
            f"Sequence length {len(normalized)} exceeds model max_len {int(max_len)}."
        )

    invalid = sorted(set(normalized).difference(SEQ_VOCAB))
    if invalid:
        raise ValueError(
            "Invalid characters in sequence: "
            f"{''.join(invalid)}. Only A, C, G, U, N are allowed."
        )
    return normalized


def load_model_config(config_path: str | Path):
    """Load an RNAformer YAML config without loading model weights."""
    Config, _ = _repo_modules()
    return Config(config_file=str(config_path))


def insert_lora_layer(model, config):
    """Apply the official RNAformer LoRA module replacement."""
    import loralib as lora

    lora_config = {
        "r": config.r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
    }

    with torch.no_grad():
        for name, _module in model.named_modules():
            if not any(
                replace_key in name
                for replace_key in config.replace_layer
            ):
                continue

            parent = model.get_submodule(".".join(name.split(".")[:-1]))
            target_name = name.split(".")[-1]
            target = model.get_submodule(name)

            if isinstance(target, torch.nn.Linear) and "qkv" in name:
                new_module = lora.MergedLinear(
                    target.in_features,
                    target.out_features,
                    bias=target.bias is not None,
                    enable_lora=[True, True, True],
                    **lora_config,
                )
                new_module.weight.copy_(target.weight)
                if target.bias is not None:
                    new_module.bias.copy_(target.bias)
            elif isinstance(target, torch.nn.Linear):
                new_module = lora.Linear(
                    target.in_features,
                    target.out_features,
                    bias=target.bias is not None,
                    **lora_config,
                )
                new_module.weight.copy_(target.weight)
                if target.bias is not None:
                    new_module.bias.copy_(target.bias)
            elif isinstance(target, torch.nn.Conv2d):
                kernel_size = target.kernel_size[0]
                new_module = lora.Conv2d(
                    target.in_channels,
                    target.out_channels,
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    bias=target.bias is not None,
                    **lora_config,
                )
                new_module.conv.weight.copy_(target.weight)
                if target.bias is not None:
                    new_module.conv.bias.copy_(target.bias)
            else:
                raise TypeError(
                    f"Unsupported LoRA target {name}: {type(target).__name__}"
                )

            setattr(parent, target_name, new_module)

    return model


def load_model(
    config_path: str | Path,
    weights_path: str | Path,
    device: str = "auto",
    cycling_steps: int | None = None,
    config=None,
):
    """Load an official RNAformer checkpoint in fp32."""
    resolved_device = resolve_device(device)
    if cycling_steps is not None:
        cycling_steps = validate_cycling_steps(cycling_steps)

    Config, RiboFormer = _repo_modules()
    if config is None:
        config = Config(config_file=str(config_path))

    state_dict = torch.load(
        weights_path,
        map_location=resolved_device,
        weights_only=True,
    )

    # The official fine-tuned LoRA checkpoints contain recycling weights even
    # though their YAML declares cycling: false. The upstream CLI enables
    # cycling before construction when a nonzero cycle count is requested.
    configured_cycling = getattr(config.RNAformer, "cycling", False)
    checkpoint_has_cycling = any(
        "recycle_pair_norm." in key for key in state_dict
    )
    model_config = config.RNAformer
    if cycling_steps:
        config.RNAformer.cycling = cycling_steps
    elif checkpoint_has_cycling and not configured_cycling:
        # Build the checkpoint-compatible modules without changing the
        # caller's model config. Explicit zero still disables cycling below.
        model_config = copy.copy(config.RNAformer)
        model_config.cycling = 1

    model = RiboFormer(model_config)
    if bool(getattr(config, "lora", False)):
        model = insert_lora_layer(model, config)

    model.load_state_dict(state_dict, strict=True)
    model = model.float().to(resolved_device).eval()
    if cycling_steps and getattr(model, "cycling", False):
        model.cycle_steps = cycling_steps
    elif checkpoint_has_cycling and not configured_cycling:
        model.cycling = False
    return model, config, resolved_device


def sequence2index_vector(sequence: str) -> torch.Tensor:
    """Convert an RNA sequence to RNAformer vocabulary indices."""
    normalized = sequence.upper().replace("T", "U")
    indices = [SEQ_TO_INDEX.get(base, SEQ_TO_INDEX["N"]) for base in normalized]
    return torch.tensor(indices, dtype=torch.long)


def compute_probability_matrix(
    logits: torch.Tensor,
    pair_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the masked, canonical last-channel base-pair probabilities."""
    if logits.ndim != 4:
        raise ValueError(
            f"Expected batched 4D logits, got shape {tuple(logits.shape)}"
        )

    if pair_mask.ndim > 2:
        if pair_mask.shape[0] != 1:
            raise ValueError(
                f"Expected one pair mask, got shape {tuple(pair_mask.shape)}"
            )
        pair_mask = pair_mask[0]
    pair_probabilities = torch.sigmoid(logits[0, :, :, -1].float())
    if pair_mask.shape != pair_probabilities.shape:
        raise ValueError(
            "Pair mask shape "
            f"{tuple(pair_mask.shape)} does not match probabilities "
            f"{tuple(pair_probabilities.shape)}"
        )

    pair_mask = pair_mask.to(dtype=torch.bool)
    invalid_pair_mask = pair_mask | pair_mask.transpose(0, 1)
    pair_probabilities = pair_probabilities.masked_fill(invalid_pair_mask, 0.0)
    canonical = torch.maximum(
        pair_probabilities,
        pair_probabilities.transpose(0, 1),
    )
    canonical.fill_diagonal_(0.0)
    return canonical


def predict_probability_matrix(
    model,
    sequence: str,
    device: str,
    cycling_steps: int | None = None,
    is_pdb: bool | None = None,
) -> np.ndarray:
    """Run RNAformer and return canonical base-pair probabilities."""
    src_seq = sequence2index_vector(sequence).unsqueeze(0).to(device)
    src_len = torch.tensor([len(sequence)], dtype=torch.long, device=device)
    pdb_value = 1.0 if is_pdb is None else float(bool(is_pdb))
    pdb_sample = torch.tensor([[pdb_value]], dtype=torch.float32, device=device)
    if cycling_steps is None:
        max_cycle = applied_cycling_steps(model)
    else:
        requested_cycles = validate_cycling_steps(cycling_steps)
        max_cycle = (
            requested_cycles
            if requested_cycles > 0
            else applied_cycling_steps(model)
        )

    with torch.no_grad():
        logits, pair_mask = model(
            src_seq,
            src_len,
            pdb_sample,
            max_cycle=max_cycle,
        )
        probabilities = compute_probability_matrix(logits, pair_mask)
    return probabilities.detach().cpu().numpy()


def extract_matrix_pairs(
    probabilities: torch.Tensor | np.ndarray,
    threshold: float = 0.5,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Extract canonical pairs from the full probability matrix."""
    threshold = validate_threshold(threshold)
    if torch.is_tensor(probabilities):
        probabilities = probabilities.detach().cpu().numpy()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != probabilities.shape[1]:
        raise ValueError(
            "Expected a square probability matrix, got "
            f"shape {probabilities.shape}"
        )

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


def _pairs_cross(
    first: tuple[int, int],
    second: tuple[int, int],
) -> bool:
    i, j = first
    k, length = second
    return (i < k < j < length) or (k < i < length < j)


def decode_noncrossing_pairs(
    pairs: Sequence[tuple[int, int]],
    confidence_scores: Sequence[float],
) -> tuple[list[tuple[int, int]], list[float]]:
    """Greedily decode a legal structure from canonical pair candidates."""
    if len(pairs) != len(confidence_scores):
        raise ValueError("pairs and confidence_scores must have equal length")

    ranked = sorted(
        zip(pairs, confidence_scores),
        key=lambda item: (-float(item[1]), item[0]),
    )
    decoded_pairs = []
    decoded_scores = []
    used_bases = set()

    for pair, score in ranked:
        i, j = pair
        if i >= j:
            raise ValueError(f"Expected canonical pair, got {pair}")
        if i in used_bases or j in used_bases:
            continue
        if any(_pairs_cross(pair, accepted) for accepted in decoded_pairs):
            continue

        decoded_pairs.append(pair)
        decoded_scores.append(float(score))
        used_bases.update(pair)

    return decoded_pairs, decoded_scores


def analyze_probability_matrix(
    probabilities: torch.Tensor | np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Build the canonical-pair and decoded-structure result fields."""
    matrix_pairs, matrix_confidence_scores = extract_matrix_pairs(
        probabilities,
        threshold=threshold,
    )
    base_pairs, confidence_scores = decode_noncrossing_pairs(
        matrix_pairs,
        matrix_confidence_scores,
    )
    return {
        "base_pairs": base_pairs,
        "confidence_scores": confidence_scores,
        "matrix_pairs": matrix_pairs,
        "matrix_confidence_scores": matrix_confidence_scores,
        "raw_total_pairs": len(matrix_pairs),
        "total_pairs": len(base_pairs),
        "decode_strategy": DECODE_STRATEGY,
    }


def applied_cycling_steps(model) -> int:
    """Return the cycle count that the model will actually apply."""
    if not getattr(model, "cycling", False):
        return 0
    return int(getattr(model, "cycle_steps", 0))


def predict_structure(
    model,
    config,
    sequence: str,
    device: str,
    confidence_threshold: float = 0.5,
    cycling_steps: int | None = None,
) -> dict:
    """Predict and decode a legal RNA secondary structure."""
    confidence_threshold = validate_threshold(confidence_threshold)
    probabilities = predict_probability_matrix(
        model,
        sequence,
        device,
        cycling_steps=cycling_steps,
    )
    result = {
        "sequence": sequence,
        "sequence_length": len(sequence),
        "cycling_steps": (
            int(cycling_steps)
            if cycling_steps is not None
            else applied_cycling_steps(model)
        ),
        "cycling_applied": applied_cycling_steps(model),
        "device": device,
        "threshold": float(confidence_threshold),
    }
    result.update(
        analyze_probability_matrix(
            probabilities,
            threshold=confidence_threshold,
        )
    )
    return result
