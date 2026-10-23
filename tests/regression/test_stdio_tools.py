"""External stdio regressions for tool handlers that produce console output."""

from __future__ import annotations

import hashlib
import json
import selectors
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


class QuietFileHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def start_fixture_server(directory: Path) -> tuple[ThreadingHTTPServer, threading.Thread]:
    handler = lambda *args, **kwargs: QuietFileHandler(  # noqa: E731
        *args,
        directory=str(directory),
        **kwargs,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_external_stdio_download_has_zero_protocol_pollution(
    tmp_path: Path,
) -> None:
    fixture_bytes = b"official-test-sets-fixture"
    served_dir = tmp_path / "served"
    served_dir.mkdir()
    (served_dir / "test_sets.plk").write_bytes(fixture_bytes)
    downloads_dir = tmp_path / "downloads"
    server, thread = start_fixture_server(served_dir)
    base_url = f"http://127.0.0.1:{server.server_port}"

    wrapper = tmp_path / "stdio_download_server.py"
    wrapper.write_text(
        "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT / 'scripts')!r})",
                "import rna_model_manager",
                f"rna_model_manager.DEFAULT_CONFIG['base_url'] = {base_url!r}",
                (
                    "rna_model_manager.DEFAULT_CONFIG['data_dir'] = "
                    f"{str(downloads_dir)!r}"
                ),
                "rna_model_manager.DATASETS_INFO['test_sets'] = {",
                "    'description': 'stdio regression fixture',",
                "    'files': ['test_sets.plk'],",
                "    'url': 'test_sets.plk',",
                f"    'size_bytes': {len(fixture_bytes)},",
                (
                    "    'sha256': "
                    f"{hashlib.sha256(fixture_bytes).hexdigest()!r},"
                ),
                "    'evaluation_selectors': {},",
                "}",
                f"sys.path.insert(0, {str(ROOT / 'src')!r})",
                "import server",
                "server.main()",
                "",
            ]
        )
    )
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "stdio-download", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "manage_rna_models",
                "arguments": {
                    "action": "download",
                    "dataset_name": "test_sets",
                },
            },
        },
    ]
    payload = "".join(
        json.dumps(message, separators=(",", ":")) + "\n"
        for message in messages
    )
    process = subprocess.Popen(
        [sys.executable, str(wrapper)],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    responses = []
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        process.stdin.write(payload)
        process.stdin.flush()
        deadline = time.monotonic() + 15
        while {response.get("id") for response in responses} != {1, 2}:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("MCP responses were not received")
            line = process.stdout.readline()
            if not line:
                raise TimeoutError("MCP server closed stdout before responding")
            try:
                responses.append(json.loads(line))
            except json.JSONDecodeError:
                pytest.fail(f"stdout protocol pollution: {line.rstrip()!r}")

        process.stdin.close()
        process.wait(timeout=10)
        stdout_tail = process.stdout.read()
        stderr = process.stderr.read()
    except (TimeoutError, subprocess.TimeoutExpired):
        process.kill()
        process.communicate()
        pytest.fail("external stdio download server did not finish")
    finally:
        selector.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert process.returncode == 0, stderr[-4000:]
    assert [response["id"] for response in responses] == [1, 2]
    assert stdout_tail == ""
    assert (downloads_dir / "test_sets.plk").read_bytes() == fixture_bytes
