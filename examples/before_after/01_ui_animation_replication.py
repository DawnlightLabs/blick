"""01 · Replicating fast UI animations: 1 FPS sampling vs Blick burst=3 + ROI crop.

To rebuild a sub-second animation (onset -> peak -> settle) an agent needs several frames
*inside* it. A 1 FPS sampler gets at most one; Blick fires on the motion and adds frames
at +100 ms and +250 ms, cropped to the region that moved.

    python 01_ui_animation_replication.py path/to/ui_recording.mp4

Ground truth: RGB pixel-diff teacher windows (see _common.py). "Short" = under 0.5 s.
"""

from __future__ import annotations

import sys

from _common import (
    activity_windows,
    claude_image_tokens,
    frames_in,
    one_fps_times,
    pct,
    rgb_activity,
    table,
)

import blick

SLACK = 0.10  # count a frame up to 100 ms after the teacher's last changed frame (the settle)


def main(video: str) -> None:
    act = rgb_activity(video)
    wins = activity_windows(act)
    short = [w for w in wins if w[1] - w[0] < 0.5]

    # Without Blick: one full frame per second.
    fps1 = one_fps_times(act.duration)
    fps1_tokens = len(fps1) * claude_image_tokens(act.width, act.height)

    # With Blick: trigger frame + 2 burst frames, ROI-cropped.
    events = list(blick.watch(video, preset="balanced", burst=3, decode_rgb=False))
    blick_times, blick_tokens = [], 0
    for ev in events:
        x1, y1, x2, y2 = ev.roi_box
        per_image = claude_image_tokens(x2 - x1, y2 - y1)
        for t in [ev.timestamp_sec, *ev.burst_timestamps]:
            blick_times.append(t)
            blick_tokens += per_image

    def coverage(times: list[float], need: int, wins_: list[tuple[float, float]]) -> str:
        hit = sum(1 for s, e in wins_ if frames_in(times, s, e, SLACK) >= need)
        return f"{hit}/{len(wins_)} ({pct(hit, len(wins_))})"

    print(f"\n{video}\n{act.duration:.1f}s, {act.width}x{act.height}, "
          f"{len(wins)} change windows ({len(short)} shorter than 0.5 s)\n")
    print(table([
        ("Images sent", f"{len(fps1)}", f"{len(blick_times)} ({len(events)} triggers x up to 3)"),
        ("Claude image tokens (est.)", f"{fps1_tokens:,}",
         f"{blick_tokens:,} ({100 * (blick_tokens / fps1_tokens - 1):+.1f}%)"),
        ("Short animations seen (>=1 frame)", coverage(fps1, 1, short), coverage(blick_times, 1, short)),
        ("Short animations with >=3 frames", coverage(fps1, 3, short), coverage(blick_times, 3, short)),
        ("All change windows seen", coverage(fps1, 1, wins), coverage(blick_times, 1, wins)),
    ]))
    # Breakdown by how long the change lasted, plus how late Blick's first frame lands.
    buckets = [("single-frame changes (cuts)", lambda d: d < 0.02),
               ("animations 0.03-0.5 s", lambda d: 0.02 <= d < 0.5),
               ("changes >= 0.5 s", lambda d: d >= 0.5)]
    rows = []
    for name, keep in buckets:
        ws = [w for w in wins if keep(w[1] - w[0])]
        lat = [min(t for t in blick_times if t >= s - 0.05) - s
               for s, e in ws if any(s - 0.05 <= t <= e + SLACK for t in blick_times)]
        med = f"median first frame +{1000 * sorted(lat)[len(lat) // 2]:.0f} ms" if lat else "-"
        rows.append((f"{name} [{len(ws)}]: seen / >=3 frames",
                     f"{coverage(fps1, 1, ws)} / {coverage(fps1, 3, ws)}",
                     f"{coverage(blick_times, 1, ws)} / {coverage(blick_times, 3, ws)}  {med}"))
    print("\n" + table(rows))
    print("\nTokens: Claude standard tier, ceil(w/28)*ceil(h/28) per image after downscaling.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../../../test-videos/05_dynamic_island_ui.mp4")
