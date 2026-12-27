"""Debug output must not contain credentials."""

from __future__ import annotations

import http.client
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import uvicorn
from click.testing import CliRunner

from docoracle.api.structured_llm_client import StructuredLLMClient
from docoracle.cli import cli
from docoracle.server import __main__ as server_entry

SECRET = "synthetic-secret-key"


class _Handler(BaseHTTPRequestHandler):
    seen_auth: list[str | None] = []

    def do_POST(self) -> None:
        self.seen_auth.append(self.headers["Authorization"])
        self.rfile.read(int(self.headers["Content-Length"]))
        if "embeddings" in self.path:
            body = b'{"data": [{"index": 0, "embedding": [0.1]}], "usage": {}}'
        else:
            body = (
                b'{"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices":'
                b' [{"index": 0, "finish_reason": "stop",'
                b' "message": {"role": "assistant", "content": "hi"}}]}'
            )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def api_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    thread.join()
    server.server_close()


@pytest.mark.parametrize("entry", ["cli", "server"])
def test_debug_output_omits_api_key(
    entry: str,
    api_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(f"llm:\n  api_url: {api_url}\n  api_key: {SECRET}\n")
    output: list[str] = []

    def call_api(*_: object, **__: object) -> None:
        client = StructuredLLMClient(str(config))
        client.embed_batch(["text"])
        client.chat([{"role": "user", "content": "hello"}])

    monkeypatch.setattr(uvicorn, "run", call_api)
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 0)
    monkeypatch.setenv("DOCORACLE_CONFIG_PATH", str(config))
    monkeypatch.setattr(_Handler, "seen_auth", [])
    caplog.set_level(logging.DEBUG)

    if entry == "cli":
        result = CliRunner().invoke(cli, ["--config", str(config), "--debug", "serve"])
        assert result.exit_code == 0, result.output
        output.append(result.output)
    else:
        monkeypatch.setattr("sys.argv", ["docoracle-server", "--debug"])
        server_entry.main()

    output += [*capsys.readouterr(), caplog.text]
    assert _Handler.seen_auth == [f"Bearer {SECRET}"] * 2
    assert "/v1/embeddings" in caplog.text
    assert SECRET not in "".join(output)
