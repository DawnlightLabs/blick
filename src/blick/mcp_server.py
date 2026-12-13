"""`blick-mcp`: MCP server giving agents peripheral vision over videos and the screen.

Requires `pip install "blick-sdk[mcp]"`. Two transports:

    blick-mcp                                   # stdio (default): local files and the screen
    blick-mcp --transport streamable-http       # remote: public http(s) video URLs only

Register the local server in an MCP client, e.g. Claude Code:

    claude mcp add blick -- blick-mcp
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import http.client
import io
import ipaddress
import json
import os
import socket
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import numpy as np

from blick.model import BlickNanoSession
from blick.sheet import ContactSheet
from blick.stream import PRESETS, BlickEvent, BlickWatcher

MAX_IMAGE_SIDE = 1280
RECENT_LIMIT = 50
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DOWNLOAD_TIMEOUT_SEC = 30.0
MAX_REDIRECTS = 3
LOCAL_ONLY = ('the live screen, stream URLs and local files need the local stdio server: '
              'pip install "blick-sdk[mcp]" and run blick-mcp')

_remote = False  # set by build_server(remote=True): URL-only, no shared history
_session: BlickNanoSession | None = None
_lock = threading.Lock()  # one ONNX session, one watcher at a time
_recent: deque[tuple[dict[str, Any], list[bytes]]] = deque(maxlen=RECENT_LIMIT)


def _get_session() -> BlickNanoSession:
    global _session
    if _session is None:
        _session = BlickNanoSession()
    return _session


def _jpeg(arr: np.ndarray, max_side: int = MAX_IMAGE_SIDE) -> bytes:
    from PIL import Image

    im = Image.fromarray(arr)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _event_images(ev: BlickEvent) -> list[bytes]:
    frames = [ev.image, *ev.burst_frames]
    return [_jpeg(f) for f in frames if f is not None]


def _check_args(preset: str, burst: int) -> None:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    if burst not in (1, 2, 3):
        raise ValueError("burst must be 1, 2 or 3")


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def _check_public_url(url: str) -> tuple[str, str, int]:
    """Reject non-http(s) URLs and hosts that resolve to private, loopback or link-local IPs."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("video URL must be a public http:// or https:// URL")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"could not resolve {parts.hostname}") from exc
    if not infos or not all(_is_public_ip(str(info[4][0])) for info in infos):
        raise ValueError(f"refusing {parts.hostname}: it resolves to a private or local address")
    return parts.scheme, parts.hostname, port


def _download(url: str, dest: Path, max_bytes: int | None = None,
              timeout: float | None = None) -> None:
    """Stream a public URL to `dest` with size, time, redirect and SSRF limits."""
    max_bytes = MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    timeout = DOWNLOAD_TIMEOUT_SEC if timeout is None else timeout
    deadline = time.monotonic() + timeout
    limit_mb = max_bytes / 1024 / 1024
    for _ in range(MAX_REDIRECTS + 1):
        scheme, host, port = _check_public_url(url)
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        try:
            conn.connect()  # re-check the address actually connected to (DNS rebinding)
            if not _is_public_ip(str(conn.sock.getpeername()[0])):
                raise ValueError(f"refusing {host}: it resolves to a private or local address")
            parts = urlsplit(url)
            conn.request("GET", (parts.path or "/") + (f"?{parts.query}" if parts.query else ""),
                         headers={"User-Agent": "blick-mcp", "Accept": "video/*"})
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
                url = urljoin(url, resp.getheader("Location"))
                continue
            if resp.status != 200:
                raise ValueError(f"video URL returned HTTP {resp.status}")
            length = resp.getheader("Content-Length")
            if length and length.isdigit() and int(length) > max_bytes:
                raise ValueError(f"video is larger than the {limit_mb:g} MB limit")
            size = 0
            with open(dest, "wb") as f:
                while chunk := resp.read(64 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"video is larger than the {limit_mb:g} MB limit")
                    if time.monotonic() > deadline:
                        raise ValueError(f"video download took longer than {timeout:g} s")
                    f.write(chunk)
            return
        except (OSError, http.client.HTTPException) as exc:
            raise ValueError(f"could not download video: {exc}") from exc
        finally:
            conn.close()
    raise ValueError("video URL redirected too many times")


@contextlib.contextmanager
def _video_source(source: str, *, live: bool = False) -> Iterator[str]:
    """Yield something BlickWatcher can open; http(s) URLs become a temp file, always deleted."""
    if source.startswith(("http://", "https://")):
        fd, name = tempfile.mkstemp(prefix="blick-", suffix=".mp4")
        os.close(fd)
        try:
            _download(source, Path(name))
            yield name
        finally:
            Path(name).unlink(missing_ok=True)
        return
    if _remote:
        raise ValueError("This remote blick-mcp server only reads public http(s) H.264 video "
                         f"URLs: {LOCAL_ONLY}.")
    if live and (source == "screen" or source.startswith(("screen:", "rtsp://", "rtsps://"))):
        yield source
        return
    p = Path(source).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"No such video: {p}")
    yield str(p)


def _remember(event: dict[str, Any], jpgs: list[bytes]) -> None:
    if not _remote:  # remote callers must never see each other's frames
        _recent.append((event, jpgs))


def _sheet_result(sheet: ContactSheet, summary: dict) -> list[Any]:
    from mcp.server.mcpserver import Image

    canvas = sheet.render()
    summary.update(sheet=sheet.metadata(), images_returned=int(canvas is not None))
    result = [json.dumps(summary)]
    if canvas is not None:
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=90)
        result.append(Image(data=buf.getvalue(), format="jpeg"))
    return result


def inspect_video(path: str, preset: str = "balanced", burst: int = 1, max_frames: int = 30,
                  output: Literal["frames", "sheet", "dense_sheet"] = "frames") -> list[Any]:
    """Scan H.264 video (a local path, or a public http(s) URL up to 50 MB) and return JSON
    plus JPEG images.

    frames: individual selected images. sheet: one timestamped grid of selected ROI
    crops including burst follow-ups. dense_sheet: first max_frames consecutive full
    frames for short animations, bypassing selection, burst and recent history.
    Sheets take 1..30 tiles, read left to right then top to bottom. Check truncated.
    """
    from mcp.server.mcpserver import Image

    _check_args(preset, burst)
    with _video_source(path) as local:
        name = path if path.startswith(("http://", "https://")) else local
        if output == "dense_sheet":
            return _sheet_result(ContactSheet.from_clip(Path(local), max_frames),
                                 {"source": name, "output": output})
        sheet = ContactSheet(max_frames) if output == "sheet" else None
        events = []
        images = []
        with _lock:
            w = BlickWatcher(local, preset, burst=burst, session=_get_session())
            for ev in w:
                events.append(ev.to_dict())
                jpgs = _event_images(ev)
                _remember(events[-1] | {"source": name}, jpgs)
                if sheet is not None:
                    sheet.add_event(ev)
                else:
                    for j in jpgs:
                        if len(images) < max_frames:
                            images.append(Image(data=j, format="jpeg"))
    summary = {"source": name, "preset": preset, "burst": burst,
               "stats": {k: round(v, 3) for k, v in w.stats.items()},
               "events": events, "images_returned": len(images)}
    if sheet is not None:
        return _sheet_result(sheet, summary | {"output": output})
    return [json.dumps(summary), *images]


def wait_for_visual_change(source: str = "screen", timeout_sec: float = 30.0,
                           preset: str = "balanced", burst: int = 1,
                           output: Literal["frames", "sheet"] = "frames") -> list[Any]:
    """Block until something visibly changes on `source`, then return that moment.

    `source` is "screen" (desktop capture), an rtsp:// URL, a video file, or a public http(s)
    video URL (the only option on the remote server). Cheap to call
    while waiting on builds, terminals, CI or UIs: no frames are sent until a change.
    Returns JSON plus the changed region and burst follow-ups, or a timeout note.
    Use burst=3 and output="sheet" for a single timestamped image.
    """
    from mcp.server.mcpserver import Image

    _check_args(preset, burst)
    with _video_source(source, live=True) as local, _lock:
        w = BlickWatcher(local, preset, burst=burst, max_idle_sec=None,
                         max_wall_sec=timeout_sec, session=_get_session())
        events = iter(w)
        try:  # close explicitly so a screen-capture ffmpeg process stops right away
            hit = next((ev for ev in events if ev.reason == "trigger"), None)
        finally:
            events.close()  # type: ignore[attr-defined]
    if hit is None:
        return [json.dumps({"changed": False, "source": source, "timeout_sec": timeout_sec})]
    jpgs = _event_images(hit)
    _remember(hit.to_dict() | {"source": source}, jpgs)
    summary = {"changed": True, "source": source, **hit.to_dict()}
    if output == "sheet":
        sheet = ContactSheet()
        sheet.add_event(hit)
        return _sheet_result(sheet, summary | {"output": output})
    return [json.dumps(summary),
            *[Image(data=j, format="jpeg") for j in jpgs]]


def get_recent_keyframes(limit: int = 5) -> list[Any]:
    """Return the most recent frames Blick selected in this session (newest last)."""
    from mcp.server.mcpserver import Image

    items = list(_recent.copy())[-max(1, limit):]
    out: list[Any] = [json.dumps({"count": len(items), "events": [d for d, _ in items]})]
    for _, jpgs in items:
        out.extend(Image(data=j, format="jpeg") for j in jpgs)
    return out


def _user_errors(fn):
    """Surface expected failures (bad args, missing file, non-H.264) to the agent verbatim."""
    from mcp.server.mcpserver.exceptions import ToolError

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, FileNotFoundError) as exc:  # UnsupportedCodecError is a ValueError
            raise ToolError(str(exc)) from exc

    return wrapper


def build_server(remote: bool = False):
    """Build the server. remote=True accepts public video URLs only and keeps no history."""
    global _remote
    from mcp.server.mcpserver import MCPServer

    _remote = remote
    if remote:
        instructions = ("Blick finds the frames that matter in a video. Pass a public http(s) "
                        "H.264 video URL to inspect_video (output='sheet' for one image). "
                        "The live screen and local files need the local stdio server.")
        tools = (inspect_video, wait_for_visual_change)
    else:
        instructions = (
            "Blick is peripheral vision for video and the screen. Use inspect_video to get only "
            "the meaningful frames of a recording, wait_for_visual_change instead of polling "
            "screenshots, and get_recent_keyframes to re-read what was already selected."
        )
        tools = (inspect_video, wait_for_visual_change, get_recent_keyframes)
    server = MCPServer("blick", instructions=instructions)
    for fn in tools:
        server.tool(structured_output=False)(_user_errors(fn))  # returns text + images
    return server


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="blick-mcp", description="Blick MCP server.")
    ap.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio",
                    help="stdio for local coding tools (default); streamable-http for web apps")
    ap.add_argument("--host", default="0.0.0.0", help="streamable-http bind address")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8000),
                    help="streamable-http port (default: $PORT or 8000)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    remote = args.transport == "streamable-http"
    try:
        server = build_server(remote=remote)
    except ImportError:
        print('blick-mcp needs the MCP extra: pip install "blick-sdk[mcp]"')
        return 1
    if remote:  # stateless: no per-client state is kept between requests
        server.run("streamable-http", host=args.host, port=args.port, stateless_http=True)
    else:
        server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
