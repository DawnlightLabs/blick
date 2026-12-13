"""Render the Blick launch film: scene.html, timed to the voiceover, with sound.

    python scripts/teaser/render.py                      # uses scripts/teaser/voiceover.wav
    python scripts/teaser/render.py --audio my_take.wav  # re-time the film to your own read

Needs ffmpeg on PATH, numpy, PyAV, and Playwright's Chromium (`pip install playwright && playwright
install chromium`). The read plays at its natural speed: each line is cut out at the times in the
<audio>.timing.json that align.py writes, then laid on the film with the pause voiceover.json
gives it ("after"). Shots and captions follow those placed times. Scratch files go to
scripts/teaser/tmp/ (git-ignored).
"""

from __future__ import annotations

import argparse
import functools
import json
import subprocess
import threading
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = HERE / "tmp"
DEMOS = ROOT / "site" / "public" / "demos"
VIDEO = DEMOS / "blick_teaser.mp4"
POSTER = DEMOS / "blick_teaser_poster.jpg"
SOURCE = ROOT / "site" / "public" / "proof" / "source.mp4"
VOICE = HERE / "voiceover.wav"

FPS = 30
LEAD = 0.5  # silence before the first word
TARGET = -16.0  # LUFS
SIZE = {"width": 1280, "height": 720}
RATE = 48000


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
               str(path)], capture_output=True, text=True).stdout
    return float(out)


def place_voice(voice: Path, lines: list[dict]) -> tuple[list[dict], float, Path]:
    """Cut each line out of the read and lay it on the film's spacing. Returns the film timing."""
    path = voice.with_suffix(".timing.json")
    if not path.exists():
        raise SystemExit(f"No {path.name}: run align.py on {voice.name} first.")
    cuts = json.loads(path.read_text(encoding="utf-8"))
    pcm = TMP / "voice_48k.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(voice), "-ac", "1", "-ar", str(RATE),
         "-c:a", "pcm_s16le", str(pcm)])
    with wave.open(str(pcm)) as w:
        read = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    fade = np.linspace(0, 1, int(0.01 * RATE), dtype=np.float32)
    pieces, timing, at = [np.zeros(int(LEAD * RATE), np.float32)], [], LEAD
    for cut, line in zip(cuts, lines):
        a, b = int(cut["start"] * RATE), int(cut["end"] * RATE)
        seg = read[a:b].copy()
        seg[: len(fade)] *= fade
        seg[-len(fade):] *= fade[::-1]
        offset = at - cut["start"]
        captions = line["caption"].split(" / ") if line["caption"] else []
        timing.append({
            "shot": line["shot"], "start": round(at, 3), "end": round(at + len(seg) / RATE, 3),
            "chunks": [{"start": round(max(at, c + offset), 3), "text": captions[j] if j < len(captions) else ""}
                       for j, c in enumerate(cut["chunks"])],
        })
        gap = np.zeros(int(line["after"] * RATE), np.float32)
        pieces += [seg, gap]
        at += (len(seg) + len(gap)) / RATE
    out = TMP / "voice_placed.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.concatenate(pieces).astype("<i2").tobytes())
    return timing, round(at, 2), out


def motion_vectors(cell: int = 32) -> list[list[list[float]]]:
    """Real H.264 motion vectors of the source clip, averaged onto a cell×cell grid per frame."""
    import av

    container = av.open(str(SOURCE))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    gw, gh = 1280 // cell, 720 // cell + 1
    frames = []
    for frame in container.decode(stream):
        grid = np.zeros((gh, gw, 2), np.float32)
        count = np.zeros((gh, gw), np.float32)
        sd = frame.side_data.get(av.sidedata.sidedata.Type.MOTION_VECTORS)
        if sd is not None and len(sd):
            mv = sd.to_ndarray()
            scale = np.maximum(mv["motion_scale"], 1).astype(np.float32)
            sign = np.where(mv["source"] > 0, -1.0, 1.0)  # L1 vectors point backwards
            dx, dy = sign * mv["motion_x"] / scale, sign * mv["motion_y"] / scale
            gx = np.clip(mv["dst_x"] // cell, 0, gw - 1)
            gy = np.clip(mv["dst_y"] // cell, 0, gh - 1)
            np.add.at(grid, (gy, gx, 0), dx)
            np.add.at(grid, (gy, gx, 1), dy)
            np.add.at(count, (gy, gx), 1)
        grid /= np.maximum(count, 1)[..., None]
        frames.append(np.round(grid, 1).tolist())
    container.close()
    return frames


def extract_source_frames() -> None:
    out = TMP / "src"
    out.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(SOURCE), "-q:v", "2",
         "-start_number", "0", str(out / "f_%03d.jpg")])


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # silence per-request logging
        pass


def serve_repo() -> ThreadingHTTPServer:
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def sfx_track(events: list[dict], length: float, path: Path) -> None:
    """Quiet sound design: a mechanical shutter click per 1 FPS sample, one low tone when Blick wakes."""
    rng = np.random.default_rng(1)
    track = np.zeros(int(length * RATE) + RATE)

    def add(at: float, sound: np.ndarray) -> None:
        i = int(at * RATE)
        track[i:i + len(sound)] += sound[: max(0, len(track) - i)]

    def click(gain: float) -> np.ndarray:
        # Two leaves of a shutter: a bright snap, then a duller one 18 ms later, over a small thump.
        n = int(0.05 * RATE)
        x = np.arange(n) / RATE
        snap = np.diff(rng.standard_normal(n + 1)) * np.exp(-x / 0.0018)
        second = np.roll(np.diff(rng.standard_normal(n + 1)) * np.exp(-x / 0.003), int(0.018 * RATE))
        thump = np.sin(2 * np.pi * 140 * x) * np.exp(-x / 0.012)
        return gain * (0.6 * snap + 0.35 * second + 0.5 * thump)

    for e in events:
        if e["kind"] == "tick":
            add(e["t"], click(0.09))
        elif e["kind"] == "shutter":
            add(e["t"], click(0.2))
        elif e["kind"] == "wake":
            # A soft fifth, 196 Hz under 294 Hz, with a slow swell and a long tail.
            n = int(1.6 * RATE)
            x = np.arange(n) / RATE
            env = (1 - np.exp(-x / 0.06)) * np.exp(-x / 0.55)
            tone = np.sin(2 * np.pi * 196 * x) + 0.6 * np.sin(2 * np.pi * 294 * x)
            add(e["t"], 0.07 * env * tone)
    pcm = (np.clip(track, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def render(voice: Path) -> None:
    from playwright.sync_api import sync_playwright

    lines = json.loads((HERE / "voiceover.json").read_text(encoding="utf-8"))
    timing, length, placed = place_voice(voice, lines)
    print(f"  {len(timing)} lines, {length:.1f} s")
    extract_source_frames()
    (TMP / "mv.json").write_text(json.dumps(motion_vectors()), encoding="utf-8")
    server = serve_repo()
    url = f"http://127.0.0.1:{server.server_address[1]}/scripts/teaser/scene.html"
    silent = TMP / "picture.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
         "-c:v", "png", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
         "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(FPS * 2), str(silent)],
        stdin=subprocess.PIPE,
    )
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=SIZE, device_scale_factor=1)
            page.add_init_script(f"window.TIMING = {json.dumps(timing)}; window.DURATION = {length};")
            page.goto(url)
            page.evaluate("window.ready")
            events = page.evaluate("window.SFX")
            for i in range(round(length * FPS)):
                page.evaluate("t => window.seek(t)", i / FPS)
                encoder.stdin.write(page.screenshot(type="png"))
                if i % (FPS * 10) == 0:
                    print(f"  {i / FPS:4.1f} s", flush=True)
            # Poster: Blick awake over the crop, between captions.
            page.evaluate("t => window.seek(t)", page.evaluate("window.POSTER"))
            page.screenshot(path=str(POSTER), type="jpeg", quality=88)
            browser.close()
    finally:
        encoder.stdin.close()
        encoder.wait()
        server.shutdown()
    if encoder.returncode:
        raise SystemExit("ffmpeg failed to encode the film")

    sfx = TMP / "sfx.wav"
    sfx_track(events, length, sfx)
    mix = TMP / "mix.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(placed), "-i", str(sfx), "-filter_complex",
         "[1:a]volume=0.7[s];[0:a][s]amix=inputs=2:normalize=0", "-ar", str(RATE), str(mix)])
    # A linear gain to the target, then a peak limiter; the limiter costs a little, so measure again.
    gain = TARGET - loudness(mix)
    for _ in range(2):
        run(["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(mix),
             "-af", f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false,apad",
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
             "-ar", str(RATE), "-shortest", "-movflags", "+faststart", str(VIDEO)])
        gain += TARGET - loudness(VIDEO)


def loudness(path: Path) -> float:
    """Integrated loudness in LUFS (EBU R128)."""
    log = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=framelog=quiet",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(log.split("Integrated loudness:")[1].split("I:")[1].split("LUFS")[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", type=Path, default=VOICE,
                        help="voiceover to time the film to (default: scripts/teaser/voiceover.wav)")
    args = parser.parse_args()
    if not args.audio.exists():
        raise SystemExit(f"No such audio file: {args.audio}")
    print("Rendering", VIDEO.relative_to(ROOT), "to", args.audio.name)
    render(args.audio)
    print(f"Done: {VIDEO.relative_to(ROOT)} ({VIDEO.stat().st_size / 1e6:.2f} MB, "
          f"{duration(VIDEO):.1f} s, {loudness(VIDEO):.1f} LUFS), {POSTER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
