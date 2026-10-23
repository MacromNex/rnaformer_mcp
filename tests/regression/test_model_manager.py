"""Regression tests for authoritative RNAformer artifact management."""

from __future__ import annotations

import hashlib
import importlib
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterator

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


BASE_URL = "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer"
OFFICIAL_MODELS = [
    (
        "biophysical",
        "RNAformer_32M_state_dict_biophysical.pth",
        "RNAformer_32M_config_biophysical.yml",
        63_204_337,
        491,
        "bd3c90c97893bc47597305f20400adf87a4a352907598d12556000a9a6b6cc8f",
        "c4cb93a4fbe29edf737beb35cd92fc8373fe731624b59105bb94714c03b7203f",
    ),
    (
        "bprna",
        "RNAformer_32M_state_dict_bprna.pth",
        "RNAformer_32M_config_bprna.yml",
        63_501_297,
        491,
        "b2775613e9addafe30d17f7152dc985e8381826842d5d5056030006adfad6769",
        "2af84e2caed3a784c5e45101be0a04c37c94f4605d3d3e3ed82a18c4d2948054",
    ),
    (
        "intra_family",
        "RNAformer_32M_state_dict_intra_family_finetuned.pth",
        "RNAformer_32M_config_intra_family_finetuned.yml",
        73_483_284,
        731,
        "d357c43e991cb44617e2f2733cbb090abfcaf56f63ef7b2142013232e07bf9c3",
        "7f2e2a76aec247f3e467a54c173e02d1758f1b9ac14875f492219b5106e751d8",
    ),
    (
        "inter_family",
        "RNAformer_32M_state_dict_inter_family_finetuned.pth",
        "RNAformer_32M_config_inter_family_finetuned.yml",
        73_483_284,
        731,
        "bd99f8d72084af52a368a527e6394626a98e6dd132e8f7b37d6bd1b258c34a0b",
        "7f2e2a76aec247f3e467a54c173e02d1758f1b9ac14875f492219b5106e751d8",
    ),
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_manager():
    return importlib.import_module("rna_model_manager")


def send_payload(handler: BaseHTTPRequestHandler, payload: bytes) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


@contextmanager
def artifact_server(
    routes: dict[str, Callable[[BaseHTTPRequestHandler, int], None]],
) -> Iterator[tuple[str, Counter[str]]]:
    """Serve tiny local artifacts and count requests per path."""
    requests: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            request_index = requests[path]
            requests[path] += 1
            route = routes.get(path)
            if route is None:
                self.send_error(404)
                return
            route(self, request_index)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def fixture_model(
    state_payload: bytes,
    config_payload: bytes,
    *,
    state_hash: str | None = None,
    config_hash: str | None = None,
) -> dict[str, dict[str, object]]:
    return {
        "fixture": {
            "description": "Local manager fixture",
            "state_dict_file": "fixture_state.bin",
            "config_file": "fixture_config.bin",
            "url_state": "state",
            "url_config": "config",
            "state_size_bytes": len(state_payload),
            "config_size_bytes": len(config_payload),
            "state_sha256": state_hash or sha256(state_payload),
            "config_sha256": config_hash or sha256(config_payload),
        }
    }


def fixture_config(base_url: str, tmp_path: Path) -> dict[str, object]:
    return {
        "base_url": base_url,
        "models_dir": str(tmp_path / "models"),
        "data_dir": str(tmp_path / "data"),
        "timeout": 2,
        "retry_attempts": 3,
        "retry_delay": 0,
    }


@pytest.mark.parametrize(
    (
        "model_name",
        "state_file",
        "config_file",
        "state_size",
        "config_size",
        "state_hash",
        "config_hash",
    ),
    OFFICIAL_MODELS,
)
def test_official_model_metadata_matches_manifest(
    model_name: str,
    state_file: str,
    config_file: str,
    state_size: int,
    config_size: int,
    state_hash: str,
    config_hash: str,
) -> None:
    manager = model_manager()
    info = manager.MODELS_INFO[model_name]

    assert info["state_dict_file"] == state_file
    assert info["config_file"] == config_file
    assert info["url_state"] == f"models/{state_file}"
    assert info["url_config"] == f"models/{config_file}"
    assert f"{manager.DEFAULT_CONFIG['base_url']}/{info['url_state']}" == (
        f"{BASE_URL}/models/{state_file}"
    )
    assert f"{manager.DEFAULT_CONFIG['base_url']}/{info['url_config']}" == (
        f"{BASE_URL}/models/{config_file}"
    )
    assert info["state_size_bytes"] == state_size
    assert info["config_size_bytes"] == config_size
    assert info["state_sha256"] == state_hash
    assert info["config_sha256"] == config_hash
    assert "_model" not in info["state_dict_file"]
    assert "_model" not in info["config_file"]


def test_dataset_catalog_is_only_the_official_test_sets_artifact() -> None:
    manager = model_manager()
    dataset = manager.DATASETS_INFO["test_sets"]

    assert set(manager.DATASETS_INFO) == {"test_sets"}
    assert dataset["files"] == ["test_sets.plk"]
    assert dataset["url"] == "datasets/test_sets.plk"
    assert dataset["size_bytes"] == 4_228_411
    assert dataset["sha256"] == (
        "12000d35e6a0501838587a8eabb47e75572f56da8460b3ee98c51836e8aa9181"
    )


def test_status_requires_matching_size_and_hash_and_reports_actual_sizes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"valid-state"
    config_payload = b"valid-config"
    dataset_payload = b"valid-dataset"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(state_payload, config_payload),
    )
    monkeypatch.setattr(
        manager,
        "DATASETS_INFO",
        {
            "test_sets": {
                "description": "Local dataset fixture",
                "files": ["test_sets.plk"],
                "url": "dataset",
                "size_bytes": len(dataset_payload),
                "sha256": sha256(dataset_payload),
            }
        },
    )
    config = fixture_config("http://127.0.0.1:1", tmp_path)
    models_dir = Path(config["models_dir"])
    data_dir = Path(config["data_dir"])
    models_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    state_path = models_dir / "fixture_state.bin"
    config_path = models_dir / "fixture_config.bin"
    dataset_path = data_dir / "test_sets.plk"
    state_path.write_bytes(state_payload)
    config_path.write_bytes(config_payload)
    dataset_path.write_bytes(dataset_payload)

    complete = manager.run_rna_model_manager("status", config=config)["result"]
    assert complete["models"]["fixture"]["complete"] is True
    assert complete["models"]["fixture"]["total_size_bytes"] == (
        len(state_payload) + len(config_payload)
    )
    assert complete["datasets"]["test_sets"]["complete"] is True
    assert complete["datasets"]["test_sets"]["total_size_bytes"] == len(dataset_payload)

    state_path.write_bytes(b"x" * len(state_payload))
    dataset_path.write_bytes(b"x" * len(dataset_payload))
    corrupt = manager.run_rna_model_manager("status", config=config)["result"]
    assert corrupt["models"]["fixture"]["complete"] is False
    assert corrupt["models"]["fixture"]["total_size_bytes"] == (
        len(state_payload) + len(config_payload)
    )
    assert corrupt["datasets"]["test_sets"]["complete"] is False
    assert corrupt["datasets"]["test_sets"]["total_size_bytes"] == len(dataset_payload)


def test_corrupt_cached_file_is_archived_and_redownloaded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"fresh-state"
    config_payload = b"fresh-config"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(state_payload, config_payload),
    )
    config = fixture_config("", tmp_path)
    models_dir = Path(config["models_dir"])
    models_dir.mkdir(parents=True)
    state_path = models_dir / "fixture_state.bin"
    state_path.write_bytes(b"stale")

    with artifact_server(
        {
            "/state": lambda handler, _: send_payload(handler, state_payload),
            "/config": lambda handler, _: send_payload(handler, config_payload),
        }
    ) as (base_url, _):
        config["base_url"] = base_url
        response = manager.run_rna_model_manager(
            "download",
            model_name="fixture",
            config=config,
        )

    assert response.get("status") == "success"
    assert response["result"]["errors"] == []
    assert state_path.read_bytes() == state_payload
    archives = list(models_dir.glob("fixture_state.bin.corrupt-*"))
    assert len(archives) == 1
    assert archives[0].read_bytes() == b"stale"
    assert not state_path.with_name(f"{state_path.name}.part").exists()


def test_retry_recovers_from_transient_server_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"retried-state"
    config_payload = b"retried-config"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(state_payload, config_payload),
    )

    def flaky_state(handler: BaseHTTPRequestHandler, request_index: int) -> None:
        if request_index < 2:
            handler.send_error(503)
            return
        send_payload(handler, state_payload)

    with artifact_server(
        {
            "/state": flaky_state,
            "/config": lambda handler, _: send_payload(handler, config_payload),
        }
    ) as (base_url, requests):
        response = manager.run_rna_model_manager(
            "download",
            model_name="fixture",
            config=fixture_config(base_url, tmp_path),
        )

    assert response["status"] == "success"
    assert requests["/state"] == 3
    assert (tmp_path / "models" / "fixture_state.bin").read_bytes() == state_payload


def test_hash_mismatch_rejects_download_without_exposing_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"served-state"
    config_payload = b"served-config"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(
            state_payload,
            config_payload,
            state_hash=sha256(b"different-state"),
        ),
    )
    target = tmp_path / "models" / "fixture_state.bin"

    with artifact_server(
        {
            "/state": lambda handler, _: send_payload(handler, state_payload),
            "/config": lambda handler, _: send_payload(handler, config_payload),
        }
    ) as (base_url, _):
        response = manager.run_rna_model_manager(
            "download",
            model_name="fixture",
            config=fixture_config(base_url, tmp_path),
        )

    assert response["status"] == "partial"
    assert response["result"]["errors"]
    assert not target.exists()
    assert not target.with_name(f"{target.name}.part").exists()


def test_partial_model_download_reports_partial_not_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"available-state"
    config_payload = b"unavailable-config"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(state_payload, config_payload),
    )

    with artifact_server(
        {
            "/state": lambda handler, _: send_payload(handler, state_payload),
            "/config": lambda handler, _: handler.send_error(503),
        }
    ) as (base_url, _):
        response = manager.run_rna_model_manager(
            "download",
            model_name="fixture",
            config=fixture_config(base_url, tmp_path),
        )

    assert response["status"] == "partial"
    assert response["result"]["downloads"] == [
        str(tmp_path / "models" / "fixture_state.bin")
    ]
    assert len(response["result"]["errors"]) == 1
    assert not (tmp_path / "models" / "fixture_config.bin").exists()
    assert not (tmp_path / "models" / "fixture_config.bin.part").exists()


def test_download_uses_part_file_until_complete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = model_manager()
    state_payload = b"a" * (128 * 1024)
    config_payload = b"atomic-config"
    monkeypatch.setattr(
        manager,
        "MODELS_INFO",
        fixture_model(state_payload, config_payload),
    )
    first_chunk_sent = threading.Event()
    release_remaining = threading.Event()
    split_at = 64 * 1024

    def delayed_state(handler: BaseHTTPRequestHandler, _: int) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(state_payload)))
        handler.end_headers()
        handler.wfile.write(state_payload[:split_at])
        handler.wfile.flush()
        first_chunk_sent.set()
        release_remaining.wait(timeout=5)
        handler.wfile.write(state_payload[split_at:])

    target = tmp_path / "models" / "fixture_state.bin"
    part = target.with_name(f"{target.name}.part")
    errors: list[BaseException] = []

    def download() -> None:
        try:
            with artifact_server(
                {
                    "/state": delayed_state,
                    "/config": lambda handler, _: send_payload(handler, config_payload),
                }
            ) as (base_url, _):
                manager.run_rna_model_manager(
                    "download",
                    model_name="fixture",
                    config=fixture_config(base_url, tmp_path),
                )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=download)
    thread.start()
    try:
        started = first_chunk_sent.wait(timeout=5)
        target_visible = target.exists()
        part_visible = part.exists()
    finally:
        release_remaining.set()
    thread.join(timeout=10)

    assert errors == []
    assert not thread.is_alive()
    assert started
    assert not target_visible
    assert part_visible
    assert target.read_bytes() == state_payload
    assert not part.exists()


def test_cli_returns_nonzero_when_download_has_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = model_manager()
    monkeypatch.setattr(
        manager,
        "run_rna_model_manager",
        lambda **_: {
            "status": "error",
            "result": {"downloads": [], "errors": ["fixture failure"]},
            "output_file": None,
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["rna_model_manager.py", "--action", "download", "--model", "biophysical"],
    )

    assert manager.main() != 0


def test_cli_dataset_choice_rejects_evaluation_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = model_manager()
    monkeypatch.setattr(
        sys,
        "argv",
        ["rna_model_manager.py", "--action", "list_datasets", "--dataset", "pdb_ts1"],
    )

    with pytest.raises(SystemExit) as exc_info:
        manager.main()

    assert exc_info.value.code == 2
