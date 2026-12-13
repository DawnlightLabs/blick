"""03 · Waiting on a long build: 1 FPS screenshot polling vs blick-mcp `wait_for_visual_change`.

An agent waiting on a terminal, build or CI run either polls a screenshot every second or
asks Blick to wake it when the screen changes. This compares wake-ups, tokens, and how
quickly each notices new output.

    python 03_idle_terminal_watch.py                    # renders a terminal session and uses it
    python 03_idle_terminal_watch.py recording.mp4      # any H.264 screen recording

With no events file, "events" are the starts of RGB pixel-diff teacher windows.
The Blick side uses the same trigger logic as `blick-mcp`'s wait_for_visual_change
(triggers only, no heartbeat), calling it again after each wake-up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np
from _common import activity_windows, claude_image_tokens, one_fps_times, rgb_activity, table
from PIL import Image, ImageDraw, ImageFont

import blick

NOTICE_WINDOW_SEC = 1.5  # a wake-up counts for an event if it lands within 1.5 s
TERMINAL_CLIP = Path(__file__).with_name("rendered_terminal_build.mp4")


def render_terminal_clip(path: Path, seconds: float = 75.0, fps: int = 30) -> list[dict]:
    """Render a 1280x720 terminal running a long build, encoded like a screen recording."""
    W, H, LH, PAD = 1280, 720, 22, 16
    try:
        font = ImageFont.truetype("CascadiaMono.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    cmd = "npm run build"
    stack = [f"    at Object.<anonymous> (src/lib/module{i:02d}.ts:{10 + i}:{3 + i % 7})" for i in range(24)]
    # Event times sit off whole seconds so 1 FPS sampling gets no lucky alignment.
    timeline = [  # (time, lines, colour)
        (3.7, ["> vite build --mode production", "vite v6.2.0 building for production..."], "#C8C8C8"),
        (24.4, ["transforming (412) src/components/Dashboard.tsx"], "#C8C8C8"),
        (41.6, ["rendering chunks (38)..."], "#C8C8C8"),
        (58.2, ["ERROR src/app.tsx:42:7  Type 'string' is not assignable to type 'number'.", *stack,
                "BUILD FAILED in 54.6s"], "#F14C4C"),
    ]
    events = [{"t_wall": 2.3, "kind": "terminal", "msg": "typing: " + cmd}]
    events += [{"t_wall": t, "kind": "terminal", "msg": lines[0]} for t, lines, _ in timeline]

    out = av.open(str(path), mode="w")
    st = out.add_stream("libx264", rate=fps)
    cc = st.codec_context
    cc.width, cc.height, cc.pix_fmt = W, H, "yuv420p"
    cc.options = {"preset": "veryfast", "crf": "23"}
    max_rows = (H - 2 * PAD) // LH
    for n in range(int(seconds * fps)):
        t = n / fps
        typed = cmd[: max(0, min(len(cmd), int((t - 2.3) * 14)))] if t >= 2.3 else ""
        rows = [("PS C:\\work\\app> " + typed, "#E6E6E6")]
        for t_ev, lines, colour in timeline:
            if t >= t_ev:
                rows += [(line, colour) for line in lines]
        if t >= 63.3:
            rows.append(("PS C:\\work\\app> ", "#E6E6E6"))
        rows = rows[-max_rows:]  # scroll
        img = Image.new("RGB", (W, H), "#0C0C0C")
        d = ImageDraw.Draw(img)
        for i, (text, colour) in enumerate(rows):
            d.text((PAD, PAD + i * LH), text, font=font, fill=colour)
        if int(t * 2) % 2 == 0:  # blinking block cursor after the last row
            x = PAD + int(d.textlength(rows[-1][0], font=font))
            y = PAD + (len(rows) - 1) * LH
            d.rectangle([x + 2, y + 2, x + 11, y + LH - 2], fill="#E6E6E6")
        for pkt in st.encode(av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")):
            out.mux(pkt)
    for pkt in st.encode():
        out.mux(pkt)
    out.close()
    return events


def main(video: str, events: list[float], label: str) -> None:
    act = rgb_activity(video)
    W, H, dur = act.width, act.height, act.duration
    wins = activity_windows(act)
    if not events:
        events = [s for s, _ in wins]
    busy = sum(e - s + 1 / act.fps for s, e in wins)

    fps1 = one_fps_times(dur)
    trig = [e for e in blick.watch(video, preset="balanced", max_idle_sec=None, decode_rgb=False)]
    tt = [e.timestamp_sec for e in trig]

    lat1 = [next(x for x in fps1 if x >= t) - t for t in events if any(x >= t for x in fps1)]
    latb, caught = [], set()
    for t in events:
        hit = next((x for x in tt if t - 0.05 <= x <= t + NOTICE_WINDOW_SEC), None)
        if hit is not None:
            latb.append(hit - t)
            caught.add(hit)
    stray = [x for x in tt if not any(t - 0.05 <= x <= t + NOTICE_WINDOW_SEC for t in events)]
    in_idle = [x for x in stray if not any(s - 0.1 <= x <= e + 0.5 for s, e in wins)]
    fps1_idle = [x for x in fps1 if not any(s <= x <= e for s, e in wins)]
    tok1 = len(fps1) * claude_image_tokens(W, H)
    tokb = sum(claude_image_tokens(e.roi_box[2] - e.roi_box[0], e.roi_box[3] - e.roi_box[1]) for e in trig)
    def ms(xs):
        return f"{1000 * float(np.median(xs)):.0f} ms" if xs else "-"

    print(f"\n{label}\n{video}\n{dur:.1f}s, {W}x{H}, {len(events)} events, screen changing "
          f"{100 * busy / dur:.0f}% of the time\n")
    print(table([
        ("Agent wake-ups (images sent)", f"{len(fps1)}", f"{len(trig)}"),
        ("  ...while the screen was idle", f"{len(fps1_idle)}", f"{len(in_idle)}"),
        ("Events noticed", f"{len(lat1)}/{len(events)}",
         f"{len(latb)}/{len(events)} within {NOTICE_WINDOW_SEC} s"),
        ("Median time to notice", ms(lat1), ms(latb)),
        ("Claude image tokens (est.)", f"{tok1:,}", f"{tokb:,} ({100 * (tokb / tok1 - 1):+.1f}%)"),
    ]))
    missed = [t for t in events if not any(t - 0.05 <= x <= t + NOTICE_WINDOW_SEC for x in tt)]
    if missed and len(missed) <= 12:
        print("\nMissed events at:", ", ".join(f"{t:.2f}s" for t in missed))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        v = sys.argv[1]
        ev_file = Path(v.replace(".mp4", ".events.json"))
        evs = [e["t_wall"] for e in json.loads(ev_file.read_text())] if ev_file.is_file() else []
        main(v, evs, "Screen recording (events = pixel-diff teacher windows)" if not evs else "Screen recording")
    else:
        evs = render_terminal_clip(TERMINAL_CLIP)
        TERMINAL_CLIP.with_suffix(".events.json").write_text(json.dumps(evs, indent=1))
        main(str(TERMINAL_CLIP), [e["t_wall"] for e in evs], "Rendered terminal: long build with idle stretches")
