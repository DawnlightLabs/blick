"""Run a real MCP handshake and validate the built-in test image."""
import asyncio
import base64
import io
import json
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from PIL import Image

URL = "https://mcp.blick.dawnlightlabs.com/mcp"
CLIP = "https://blick.dawnlightlabs.com/proof/source.mp4?fixture=payment"


async def exercise(key=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with httpx2.AsyncClient(headers=headers, timeout=75) as client:
        if not key:
            bad = await client.post(URL, headers={"Authorization": "Bearer invalid"}, json={})
            assert bad.status_code == 401
        async with streamable_http_client(URL, http_client=client, terminate_on_close=False) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert names == {"inspect_video", "wait_for_visual_change", "inspect_attachment"}
                cases = [
                    ("inspect_video", {}),
                    ("wait_for_visual_change", {}),
                    ("inspect_video", {"path": CLIP}),
                    ("inspect_attachment", {"video": {"download_url": CLIP, "file_id": "public-test"}}),
                ]
                for name, args in cases:
                    result = await session.call_tool(name, args)
                    if args and not key:
                        assert result.is_error and "bearer key" in result.content[0].text
                        print(name, "anonymous custom input denied")
                        continue
                    assert not result.is_error, result.content[0].text
                    summary = json.loads(result.content[0].text)
                    times = summary["sheet"]["timestamps_sec"]
                    assert len(times) == 3 and times == sorted(times)
                    with Image.open(io.BytesIO(base64.b64decode(result.content[1].data))) as image:
                        assert image.format == "JPEG"
                        image.verify()
                    print(name, "JPEG", times)


if __name__ == "__main__":
    asyncio.run(exercise())
    if os.environ.get("BLICK_API_KEY"):
        asyncio.run(exercise(os.environ["BLICK_API_KEY"]))
