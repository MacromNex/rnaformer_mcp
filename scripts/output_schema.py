"""Versioned JSON document helpers for RNAformer artifacts."""

from __future__ import annotations

from typing import Any, Dict, Optional


SCHEMA_VERSION = "1.0"


def versioned_document(
    result: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a stable result/metadata document with an explicit schema version."""
    return {
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "metadata": metadata or {},
    }
