from __future__ import annotations

import asyncio
import json
import shutil

import pytest

pytest.importorskip("mcp")

from blick.mcp_server import build_server

EXPECTED = {
    "inspect_video": {"path": None, "preset": "balanced", "burst": 1, "max_frames": 30, "output": "frames"},
    "wait_for_visual_change": {"source": "screen", "timeout_sec": 30.0, "preset": "balanced", "burst": 1, "output": "frames"},
    "get_recent_keyframes": {"limit": 5},
}


@pytest.fixture(scope="module")
def server():
    return build_server()


def test_tool_schemas(server):
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == set(EXPECTED)
    for name, params in EXPECTED.items():
        props = tools[name].input_schema["properties"]
        assert set(props) == set(params)
        for k, default in params.items():
            if default is None:
                assert k in tools[name].input_schema["required"]
            else:
                assert props[k]["default"] == default
        assert tools[name].description


def test_inspect_video_returns_text_and_images(server, clip):
    r = asyncio.run(server.call_tool("inspect_video", {"path": str(clip), "burst": 3, "max_frames": 4}))
    assert not r.is_error
    summary = json.loads(r.content[0].text)
    assert summary["events"] and summary["images_returned"] == 4
    assert [c.type for c in r.content[1:]] == ["image"] * 4
    assert r.content[1].mime_type == "image/jpeg"


def test_wait_for_visual_change_on_file(server, clip):
    r = asyncio.run(server.call_tool("wait_for_visual_change", {"source": str(clip), "timeout_sec": 10}))
    data = json.loads(r.content[0].text)
    assert data["changed"] is True and data["reason"] == "trigger"
    assert r.content[1].type == "image"


def test_get_recent_keyframes(server, clip):
    asyncio.run(server.call_tool("inspect_video", {"path": str(clip)}))
    r = asyncio.run(server.call_tool("get_recent_keyframes", {"limit": 2}))
    assert json.loads(r.content[0].text)["count"] == 2


@pytest.mark.parametrize("args,match", [({"path": "missing.mp4"}, "No such video"),
                                        ({"path": "x.mp4", "preset": "fast"}, "preset")])
def test_user_errors_are_tool_errors(server, args, match):
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match=match):
        asyncio.run(server.call_tool("inspect_video", args))


@pytest.mark.skipif(shutil.which("blick-mcp") is None, reason="package not installed")
def test_stdio_end_to_end(clip):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(command="blick-mcp")
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            r = await s.call_tool("inspect_video", {"path": str(clip), "max_frames": 1})
            bad = await s.call_tool("inspect_video", {"path": "missing.mp4"})
            return names, r, bad

    names, r, bad = asyncio.run(asyncio.wait_for(run(), 60))
    assert names == set(EXPECTED)
    assert not r.is_error and r.content[1].type == "image"
    assert bad.is_error and "No such video" in bad.content[0].text


@pytest.mark.parametrize("tool,options,n", [
    ("inspect_video", {"output": "sheet", "burst": 3, "max_frames": 4}, 4),
    ("inspect_video", {"output": "dense_sheet"}, 30),
    ("wait_for_visual_change", {"output": "sheet", "burst": 3}, 3),
])
def test_sheet_output(server, clip, tool, options, n):
    import base64
    import io

    from PIL import Image

    key = "path" if tool == "inspect_video" else "source"
    r = asyncio.run(server.call_tool(tool, {key: str(clip), **options}))
    assert not r.is_error and len(r.content) == 2
    summary = json.loads(r.content[0].text)
    assert summary["images_returned"] == 1
    sheet = summary["sheet"]
    times = sheet["timestamps_sec"]
    assert len(times) == n and sorted(times) == times
    assert sheet["truncated"] == (tool == "inspect_video")
    if options["output"] == "dense_sheet":
        assert sheet["columns"] == 5 and times == [round(i / 30, 3) for i in range(30)]
    else:
        event = summary["events"][0] if tool == "inspect_video" else summary
        assert times[:3] == [event["timestamp_sec"], *event["burst_timestamps"]]
    with Image.open(io.BytesIO(base64.b64decode(r.content[1].data))) as im:
        assert im.format == "JPEG" and max(im.size) <= 1280
        im.verify()
