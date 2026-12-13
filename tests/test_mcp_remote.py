"""Remote (streamable-http) mode: CLI config, URL guardrails and local-only rejections."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError

import blick.mcp_server as ms


def test_cli_defaults_to_stdio(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    a = ms.parse_args([])
    assert (a.transport, a.host, a.port) == ("stdio", "0.0.0.0", 8000)


def test_cli_streamable_http_and_port_env(monkeypatch):
    monkeypatch.setenv("PORT", "9123")
    assert ms.parse_args(["--transport", "streamable-http"]).port == 9123
    a = ms.parse_args(["--transport", "streamable-http", "--host", "127.0.0.1", "--port", "7000"])
    assert (a.transport, a.host, a.port) == ("streamable-http", "127.0.0.1", 7000)
    with pytest.raises(SystemExit):
        ms.parse_args(["--transport", "sse"])


def test_main_runs_the_chosen_transport(monkeypatch):
    calls = []

    class Fake:
        def run(self, transport, **kw):
            calls.append((transport, kw))

    monkeypatch.setattr(ms, "build_server", lambda remote=False: Fake())
    monkeypatch.delenv("PORT", raising=False)
    assert ms.main(["--transport", "streamable-http", "--port", "8123"]) == 0
    assert ms.main([]) == 0
    assert calls == [("streamable-http", {"host": "0.0.0.0", "port": 8123, "stateless_http": True}),
                     ("stdio", {})]


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.1", "169.254.169.254",
                                "0.0.0.0", "100.64.0.1", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1",
                                "224.0.0.1"])
def test_private_and_local_ips_are_not_public(ip):
    assert not ms._is_public_ip(ip)


def test_public_ips_are_public():
    assert ms._is_public_ip("8.8.8.8") and ms._is_public_ip("2606:4700:4700::1111")


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.mp4", "http://localhost:8000/a.mp4",
                                 "http://169.254.169.254/latest/meta-data", "https://[::1]/a.mp4",
                                 "http://10.1.2.3/a.mp4"])
def test_ssrf_urls_are_rejected(url):
    with pytest.raises(ValueError, match="private or local"):
        ms._check_public_url(url)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/a.mp4", "http:///a.mp4"])
def test_non_http_urls_are_rejected(url):
    with pytest.raises(ValueError, match="http"):
        ms._check_public_url(url)


class _Handler(BaseHTTPRequestHandler):
    body = b""
    send_length = True
    routes: ClassVar[dict[str, str]] = {}

    def do_GET(self):
        if self.path in self.routes:
            self.send_response(302)
            self.send_header("Location", self.routes[self.path])
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        if self.send_length:
            self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


@pytest.fixture
def web(monkeypatch, tmp_path):
    """A local file server the guard treats as public, and a clean temp dir to watch."""
    monkeypatch.setattr(ms, "_is_public_ip", lambda ip: True)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    handler = type("H", (_Handler,), {"routes": {}})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield handler, f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()
    httpd.server_close()


def test_download_cap_is_50_mb():
    assert ms.MAX_DOWNLOAD_BYTES == 50 * 1024 * 1024 and ms.DOWNLOAD_TIMEOUT_SEC == 30


@pytest.mark.parametrize("send_length", [True, False])
def test_size_cap_rejects_and_cleans_up(web, monkeypatch, send_length):
    handler, base, tmp = web
    handler.body, handler.send_length = b"x" * 4096, send_length
    monkeypatch.setattr(ms, "MAX_DOWNLOAD_BYTES", 1024)
    with pytest.raises(ValueError, match="larger than"), ms._video_source(base + "/big.mp4"):
        pass
    assert list(tmp.iterdir()) == []


def test_redirect_to_private_host_is_rechecked(web, monkeypatch):
    handler, base, _ = web
    handler.routes["/go"] = "http://169.254.169.254/latest/meta-data"
    monkeypatch.setattr(ms, "_is_public_ip", lambda ip: not ip.startswith("169.254"))
    with pytest.raises(ValueError, match="private or local"):
        ms._download(base + "/go", web[2] / "x.mp4")


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr(ms, "_remote", False)  # restored after the test
    return ms.build_server(remote=True)


def test_remote_server_has_no_shared_history(remote):
    names = {t.name for t in asyncio.run(remote.list_tools())}
    assert names == {"inspect_video", "wait_for_visual_change"}


@pytest.mark.parametrize("tool,args", [
    ("wait_for_visual_change", {}),  # default source is "screen"
    ("wait_for_visual_change", {"source": "screen"}),
    ("wait_for_visual_change", {"source": "rtsp://10.0.0.2/cam"}),
    ("inspect_video", {"path": "tests/data/synthetic_h264.mp4"}),
    ("inspect_video", {"path": "C:/Windows/win.ini"}),
])
def test_remote_rejects_screen_and_local_files(remote, tool, args):
    with pytest.raises(ToolError, match="stdio"):
        asyncio.run(remote.call_tool(tool, args))


def test_remote_rejects_private_url(remote):
    with pytest.raises(ToolError, match="private or local"):
        asyncio.run(remote.call_tool("inspect_video", {"path": "http://127.0.0.1:9/a.mp4"}))


def test_remote_inspects_a_url_and_deletes_it(remote, web, clip):
    handler, base, tmp = web
    handler.body = clip.read_bytes()
    url = base + "/clip.mp4"
    r = asyncio.run(remote.call_tool("inspect_video", {"path": url, "output": "sheet", "burst": 3}))
    assert not r.is_error
    summary = json.loads(r.content[0].text)
    assert summary["source"] == url and summary["images_returned"] == 1
    assert r.content[1].type == "image"
    assert list(tmp.iterdir()) == []
    assert all(d["source"] != url for d, _ in ms._recent)
