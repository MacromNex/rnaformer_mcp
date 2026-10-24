"""Regression tests for the pinned upstream fp16 compatibility patch."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "patches" / "rnaformer_fp16_mask_bias.patch"
UPSTREAM = ROOT / "repo" / "RNAformer"
SETUP = ROOT / "quick_setup.sh"


def git_apply_check(*args: str) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(UPSTREAM), "apply", *args, "--check", str(PATCH)],
            capture_output=True,
            text=True,
        ).returncode
        == 0
    )


def test_fp16_patch_is_pinned_and_idempotently_applicable() -> None:
    text = PATCH.read_text()

    assert text.count("self.mask_bias = -1e9") == 2
    assert text.count("self.mask_bias = -65504.0") == 2
    assert "RNAformer/module/axial_attention.py" in text
    assert git_apply_check() or git_apply_check("--reverse")


def test_setup_applies_the_upstream_fp16_patch() -> None:
    setup = SETUP.read_text()

    assert "patches/rnaformer_fp16_mask_bias.patch" in setup
    assert "git -C \"${REPO_DIR}\" apply" in setup
