"""Render the 35-second Blick teaser from scene.html.

    python scripts/teaser/render.py                    # render video + poster
    python scripts/teaser/render.py --audio vo.wav     # mux a voiceover into the existing render

Needs ffmpeg on PATH and Playwright's Chromium (`pip install playwright && playwright install
chromium`). Every frame is a screenshot of scene.html after seek(t), piped straight into ffmpeg.
Scratch files go to scripts/teaser/tmp/ (git-ignored).
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = HERE / "tmp"
DEMOS = ROOT / "site" / "public" / "demos"
VIDEO = DEMOS / "blick_teaser.mp4"
POSTER = DEMOS / "blick_teaser_poster.jpg"
SOURCE = ROOT / "site" / "public" / "proof" / "source.mp4"

FPS = 30
DURATION = 35.0
POSTER_AT = 15.6  # the split screen, once Blick has handed over its sheet
SIZE = {"width": 1280, "height": 720}


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def extract_source_frames() -> None:
    out = TMP / "src"
    out.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(SOURCE), "-q:v", "2",
         "-start_number", "0", str(out / "f_%03d.jpg")])


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # noqa: D102 - silence per-request logging
        pass


def serve_repo() -> ThreadingHTTPServer:
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def render() -> None:
    from playwright.sync_api import sync_playwright

    extract_source_frames()
    captions = json.loads((HERE / "captions.json").read_text(encoding="utf-8"))
    server = serve_repo()
    url = f"http://127.0.0.1:{server.server_address[1]}/scripts/teaser/scene.html"
    frames = round(DURATION * FPS)
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
         "-c:v", "png", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
         "-tune", "animation", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(FPS * 2),
         "-movflags", "+faststart", str(VIDEO)],
        stdin=subprocess.PIPE,
    )
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=SIZE, device_scale_factor=1)
            page.add_init_script(f"window.CAPTIONS = {json.dumps(captions)};")
            page.goto(url)
            page.evaluate("window.ready")
            for i in range(frames):
                page.evaluate("t => window.seek(t)", i / FPS)
                encoder.stdin.write(page.screenshot(type="png"))
                if i % (FPS * 5) == 0:
                    print(f"  {i / FPS:4.1f} s", flush=True)
            page.evaluate("t => window.seek(t)", POSTER_AT)
            page.screenshot(path=str(POSTER), type="jpeg", quality=88)
            browser.close()
    finally:
        encoder.stdin.close()
        encoder.wait()
        server.shutdown()
    if encoder.returncode:
        raise SystemExit("ffmpeg failed to encode the teaser")


def mux(audio: Path) -> None:
    """Replace the soundtrack with a loudness-normalised voiceover.

    apad pads a short take with silence, so -shortest always ends on the video's last frame.
    """
    if not audio.exists():
        raise SystemExit(f"No such audio file: {audio}")
    TMP.mkdir(exist_ok=True)
    out = TMP / "muxed.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(VIDEO), "-i", str(audio),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,apad", "-c:a", "aac", "-b:a", "160k",
         "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out)])
    shutil.move(out, VIDEO)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", type=Path, help="voiceover to mux into the existing render")
    parser.add_argument("--render", action="store_true", help="re-render even with --audio")
    args = parser.parse_args()
    if args.render or not args.audio or not VIDEO.exists():
        print("Rendering", VIDEO.relative_to(ROOT))
        render()
    if args.audio:
        print("Muxing", args.audio)
        mux(args.audio)
    size = VIDEO.stat().st_size / 1e6
    print(f"Done: {VIDEO.relative_to(ROOT)} ({size:.2f} MB), {POSTER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
