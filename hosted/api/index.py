"""Stateless Blick MCP for Vercel. Only the bundled example is anonymous."""
import hmac
import os
import threading
import time
from collections import OrderedDict, deque
from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Literal, NotRequired
from typing_extensions import TypedDict
from urllib.parse import urlsplit

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from starlette.responses import JSONResponse, RedirectResponse

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SAMPLE = "https://blick.dawnlightlabs.com/proof/source.mp4"
DOCS = "https://blick.dawnlightlabs.com/docs"
api = MCPServer("Blick", instructions="Select motion from H.264 MP4. Start with inspect_video(). "
                "Only the sample works anonymously. Never ask users to paste tokens in chat.")
authorized = ContextVar("authorized", default=False)
busy = threading.Lock()
buckets = OrderedDict()
guard = threading.Lock()
read = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)


def allow(client):
    # Warm-instance throttle. Distributed quotas belong at the gateway.
    with guard:
        now = time.monotonic()
        q = buckets.setdefault(client, deque())
        buckets.move_to_end(client)
        if len(buckets) > 1024:
            buckets.popitem(last=False)
        while q and now-q[0] >= 60:
            q.popleft()
        if len(q) >= 60:
            return False
        q.append(now)
        return True


@lru_cache(maxsize=1)
def model():
    from blick import BlickNanoSession
    return BlickNanoSession(ASSETS / "nano.onnx")


@contextmanager
def source_file(url):
    if url == SAMPLE:
        yield ASSETS / "sample.mp4"
        return
    if not authorized.get():
        raise ValueError("Only the sample is public. Configure a bearer key or run Blick locally.")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.port not in (443, None):
        raise ValueError("Use a direct public HTTPS MP4 URL on port 443.")
    from blick.mcp_server import _video_source
    with _video_source(url) as path:
        yield Path(path)


def process(url, preset, burst, limit, wait=None):
    if not 1 <= limit <= 30 or burst not in (1, 2, 3):
        raise ValueError("Choose 1–30 tiles and burst 1–3.")
    if not busy.acquire(timeout=3):
        raise ValueError("Busy. Retry in a few seconds.")
    try:
        import av
        from blick import BlickWatcher, ContactSheet
        from blick.mcp_server import _sheet_result

        class MP4Watcher(BlickWatcher):
            def _open(self):
                return self.source, {"format": "mov", "options": {"protocol_whitelist": "file"}}, None

        with source_file(url) as path:
            with av.open(str(path), format="mov", options={"protocol_whitelist":"file"}) as media:
                if not media.streams.video:
                    raise ValueError("Missing video track.")
                track = media.streams.video[0]
                if track.codec_context.name != "h264" or track.width * track.height > 1920*1080:
                    raise ValueError("Use H.264 MP4 up to 1080p.")
                if not media.duration or media.duration > 240 * av.time_base:
                    raise ValueError("Use a clip with a known duration up to 240 seconds.")
            watcher = MP4Watcher(path, preset, burst=burst, session=model(),
                                 max_idle_sec=None if wait else "preset",
                                 max_wall_sec=wait or 65, cap_seconds=240)
            sheet = ContactSheet(limit)
            events = 0
            with closing(iter(watcher)) as stream:
                for ev in stream:
                    if wait and ev.reason != "trigger":
                        continue
                    sheet.add_event(ev)
                    events += 1
                    if wait or sheet.truncated:
                        break
            summary = {"events_seen": events, "preset": preset, "burst": burst,
                       "scope": "First detected change" if wait else "First selected frames only"}
            if wait:
                summary["changed"] = bool(events)
            return _sheet_result(sheet, summary)
    except Exception as exc:
        # Keep signed URLs, credentials and server paths out of tool responses.
        if isinstance(exc, ValueError) and str(exc).startswith(("Only the sample", "Use ", "Missing video")):
            raise ToolError(str(exc)) from None
        raise ToolError("Could not read video. Check codec, public access, size and duration.") from None
    finally:
        busy.release()


Preset = Literal["balanced", "high_recall", "ultra_saver"]


@api.tool(annotations=read, structured_output=False)
def inspect_video(path: str = SAMPLE, preset: Preset = "balanced", burst: int = 3,
                  max_frames: int = 12, output: Literal["sheet"] = "sheet"):
    """Return timestamped selected crops as one JPEG plus metadata. Max 30 tiles.
    Omit path for a public payment demo. Other public HTTPS MP4 links require a bearer key.
    Never send a local path. Check sheet.truncated before generalizing."""
    return process(path, preset, burst, max_frames)


@api.tool(annotations=read, structured_output=False)
def wait_for_visual_change(source: str = SAMPLE, timeout_sec: int = 30,
                           preset: Preset = "balanced", burst: int = 3):
    """Find the first trigger in a recording. Hosted mode cannot watch a desktop."""
    if not 1 <= timeout_sec <= 60:
        raise ValueError("Choose a timeout from 1 to 60 seconds.")
    return process(source, preset, burst, 3, timeout_sec)


class Attachment(TypedDict):
    download_url: str
    file_id: str
    file_name: NotRequired[str]
    mime_type: NotRequired[str]


@api.tool(annotations=read, structured_output=False, meta={"openai/fileParams": ["video"]})
def inspect_attachment(video: Attachment, burst: int = 3):
    """Inspect an authorized client attachment containing a temporary HTTPS download_url.
    Requires a bearer key and client file handoff. Never paste credentials into arguments."""
    return process(video.get("download_url", ""), "balanced", burst, 12)


transport = api.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0",
                                    max_request_body_size=65536)


async def app(scope, receive, send):
    if scope["type"] != "http":
        return await transport(scope, receive, send)
    headers = dict(scope["headers"])
    key = os.environ.get("BLICK_API_KEY", "").strip()
    token = headers.get(b"authorization", b"")
    valid = bool(key) and hmac.compare_digest(token, ("Bearer "+key).encode())
    client = headers.get(b"x-vercel-forwarded-for", headers.get(b"x-forwarded-for", b"local")).split(b",")[0]
    if headers.get(b"origin") and headers[b"origin"] not in (b"https://blick.dawnlightlabs.com", b"https://mcp.blick.dawnlightlabs.com"):
        response = JSONResponse({"error":"Origin not allowed"}, status_code=403)
    elif scope["path"] == "/":
        response = RedirectResponse(DOCS)
    elif scope["path"] == "/health":
        response = JSONResponse({"service":"blick", "ready":(ASSETS/"nano.onnx").is_file(),
                                 "transport":"streamable-http"})
    elif scope["path"].rstrip("/") != "/mcp":
        response = JSONResponse({"docs": DOCS}, status_code=404)
    elif token and not valid:
        response = JSONResponse({"error":"Invalid bearer token"}, status_code=401)
    elif not allow(client):
        response = JSONResponse({"error":"Retry later"}, status_code=429, headers={"Retry-After":"60"})
    else:
        marker = authorized.set(valid)
        try:
            return await transport(dict(scope, path="/mcp"), receive, send)
        finally:
            authorized.reset(marker)
    await response(scope, receive, send)
