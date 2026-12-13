"""02 · UI notification / modal QA: 1 FPS screenshots vs Blick triggers + ROI crop.

A QA agent wants to know *when* a notification or modal appears and to read it. 1 FPS sends
a full screenshot every second; Blick sends a frame only when something changes, cropped to
the region that changed.

    python 02_ui_notification_qa.py recording.mp4 [recording.events.json] [preset]

The events file lists when each UI element was fired, e.g.
    [{"t_wall": 6.0, "kind": "notification", "msg": "Build failed"}, ...]
Appearance/disappearance times are then measured from pixels inside that element's screen
region (RGB pixel-diff teacher), so ground truth does not rely on the log's clock.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _common import activity_windows, claude_image_tokens, one_fps_times, pct, rgb_activity, table

import blick

# Where each element appears on the recorded 1280x800 Windows desktop, as (x1, y1, x2, y2) in 0..1.
REGIONS = {"notification": (0.72, 0.78, 1.0, 0.96), "modal": (0.40, 0.38, 0.62, 0.62)}
DETECT_WINDOW_SEC = 1.0  # a trigger counts if it lands within 1 s of the element appearing


def overlap_frac(box_px, region, W, H) -> float:
    """Fraction of the element's region that lies inside the crop Blick sends."""
    x1, y1, x2, y2 = box_px
    rx1, ry1, rx2, ry2 = region[0] * W, region[1] * H, region[2] * W, region[3] * H
    ix = max(0.0, min(x2, rx2) - max(x1, rx1))
    iy = max(0.0, min(y2, ry2) - max(y1, ry1))
    return (ix * iy) / ((rx2 - rx1) * (ry2 - ry1))


def ground_truth(video: str, log: list[dict]) -> list[dict]:
    truth, cache = [], {}
    for ev in log:
        region = REGIONS[ev["kind"]]
        if ev["kind"] not in cache:
            act = rgb_activity(video, region=region)
            cache[ev["kind"]] = (act, activity_windows(act))
        act, wins = cache[ev["kind"]]
        starts = [w for w in wins if ev["t_wall"] - 1.0 <= w[0] <= ev["t_wall"] + 3.0]
        if not starts:
            truth.append({**ev, "appear": None})
            continue
        appear = starts[0][0]
        later = [w[0] for w in wins if w[0] > starts[0][1] + 0.3]
        truth.append({**ev, "appear": appear, "gone": later[0] if later else act.duration})
    return truth


def main(video: str, events_path: str, preset: str = "balanced") -> None:
    log = json.loads(Path(events_path).read_text())
    truth = ground_truth(video, log)
    full = rgb_activity(video, region=(0, 0, 0.05, 0.05))  # cheap pass for duration/size
    W, H, dur = full.width, full.height, full.duration

    fps1 = one_fps_times(dur)
    events = list(blick.watch(video, preset=preset, decode_rgb=False))
    trig = [e for e in events if e.reason == "trigger"]

    print(f"\n{video}  [preset={preset}]\n{dur:.1f}s, {W}x{H}, {len(log)} fired UI elements\n")
    print(f"{'element':<38}{'visible':>14}   {'1 FPS: first frame':<20}{'Blick: first trigger / crop'}")
    seen1 = seenb = in_crop = 0
    lat1, latb, used = [], [], set()
    for t in truth:
        name = f"{t['kind']}: {t['msg']}"[:36]
        if t["appear"] is None:
            print(f"{name:<38}{'not found':>14}")
            continue
        a, g = t["appear"], t["gone"]
        f = next((x for x in fps1 if a <= x <= g), None)
        b = next((e for e in trig if a - 0.05 <= e.timestamp_sec <= a + DETECT_WINDOW_SEC), None)
        s1 = f"+{1000 * (f - a):.0f} ms" if f is not None else "missed"
        if b is not None:
            used.add(b.frame_index)
            ov = overlap_frac(b.roi_box, REGIONS[t["kind"]], W, H)
            sb = f"+{1000 * (b.timestamp_sec - a):.0f} ms, {100 * ov:.0f}% in {'crop' if b.cropped else 'full frame'}"
            seenb += 1
            latb.append(b.timestamp_sec - a)
            in_crop += ov >= 0.8
        else:
            sb = "missed"
        if f is not None:
            seen1 += 1
            lat1.append(f - a)
        print(f"{name:<38}{f'{a:.2f}-{g:.2f}s':>14}   {s1:<20}{sb}")

    n = sum(1 for t in truth if t["appear"] is not None)
    tok1 = len(fps1) * claude_image_tokens(W, H)
    tokb = sum(claude_image_tokens(e.roi_box[2] - e.roi_box[0], e.roi_box[3] - e.roi_box[1]) for e in events)
    other = len([e for e in trig if e.frame_index not in used])
    def mean(xs):
        return f"{1000 * sum(xs) / len(xs):.0f} ms" if xs else "-"
    print()
    print(table([
        ("UI elements caught", f"{seen1}/{n} ({pct(seen1, n)})", f"{seenb}/{n} ({pct(seenb, n)}) within {DETECT_WINDOW_SEC:.0f} s"),
        ("Mean time to first frame", mean(lat1), mean(latb)),
        ("Element >=80% inside the image", f"{seen1}/{n} (full frames)", f"{in_crop}/{seenb}"),
        ("Images sent", f"{len(fps1)} full frames", f"{len(events)} ({len(trig)} triggers, {other} from other activity)"),
        ("Claude image tokens (est.)", f"{tok1:,}", f"{tokb:,} ({100 * (tokb / tok1 - 1):+.1f}%)"),
    ]))


if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else "../../../test-videos/12_windows_notifications.mp4"
    ev_path = sys.argv[2] if len(sys.argv) > 2 else v.replace(".mp4", ".events.json")
    main(v, ev_path, sys.argv[3] if len(sys.argv) > 3 else "balanced")
