"""Stdio transport lifecycle helpers for the project MCP server."""

from __future__ import annotations

import sys
from contextlib import suppress
from typing import Any, Callable, TextIO


def run_stdio(
    server: Any,
    *,
    shutdown: Callable[[], Any] | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run FastMCP over stdio, then release the process write stream."""
    write_stream = stdout if stdout is not None else sys.stdout
    try:
        server.run(transport="stdio")
    finally:
        try:
            if shutdown is not None:
                shutdown()
        finally:
            with suppress(BrokenPipeError, OSError, ValueError):
                write_stream.flush()
            with suppress(BrokenPipeError, OSError, ValueError):
                write_stream.close()
