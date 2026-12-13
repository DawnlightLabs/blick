# Before / After: Without Blick vs With Blick

Four runnable comparisons. Every number below was measured on one laptop (Intel Core Ultra 7 255H,
Windows 11, CPU only) on 13 Dec 2026 with `blick` from this repo. Results are reported as they came
out, including where Blick loses.

```bash
pip install -e ".[mcp]"          # from the repo root
cd examples/before_after
python 01_ui_animation_replication.py your_ui_recording.mp4
python 02_ui_notification_qa.py your_recording.mp4 your_recording.events.json [preset]
python 03_idle_terminal_watch.py                 # renders its own terminal clip
python 03_idle_terminal_watch.py your_screen_recording.mp4
python 04_edge_multistream.py clip1.mp4 clip2.mp4 ...
```

**How things are measured.** Ground truth is an offline RGB pixel-diff "teacher" (`_common.py`):
each frame is shrunk to 160x90 grayscale and compared with the previous one (change > 2.0 gray
levels, gaps under 0.2 s merged). It is a proxy, not human labels, and the same constants apply to
every clip. Token counts use Claude's documented image cost, `ceil(w/28) * ceil(h/28)` per image after
downscaling to the standard tier (≤ 1568 px, ≤ 1568 tokens). Gemini bills a flat amount per image, so
ROI crops save latency there rather than tokens. Our test clips are not redistributed: films are
copyrighted and the screen recordings show a private desktop.

## 01 · Fast UI animations (`burst=3` + ROI crop)

105 s iPhone UI recording (1280x720), 54 change windows. Blick `balanced`, `burst=3`.

| | Without Blick (1 FPS) | With Blick |
|---|---|---|
| Images sent | 106 | 147 (49 triggers × up to 3) |
| Claude image tokens | 126,776 | 91,761 (**−27.6%**) |
| Changes ≥ 0.5 s: seen / ≥ 3 frames inside | 8/13 / 3/13 | 11/13 / **10/13** |
| Animations 0.03–0.5 s: seen / ≥ 3 frames | 6/19 / 0/19 | 8/19 / 2/19 |
| Single-frame changes (cuts): seen | 5/22 | 9/22 |

Burst shines on animations of half a second or more (3+ frames for 10 of 13 vs 3 of 13). On shorter
ones Blick sees more of them than 1 FPS but usually fires mid-animation, so the +100/+250 ms frames
land after it has settled. Blick sends *more* images than 1 FPS here, but crops make them cheaper.

## 02 · UI notification and modal QA

40 s recording of a real Windows desktop (1280x800) with 3 OS notifications (visible ~6 s) and 3
one-second modal popups, plus ordinary typing in the background. Appearance times are measured from
pixels in each element's screen region.

| | Without Blick (1 FPS) | Blick `balanced` | Blick `high_recall` |
|---|---|---|---|
| UI elements caught | **6/6** | 4/6 | 5/6 |
| Mean time to first frame | 661 ms | **25 ms** | **20 ms** |
| Element ≥ 80% inside the image sent | 6/6 (full frames) | 2/4 | 3/5 |
| Images sent | 40 full frames | 18 (13 from other activity) | 20 (15 from other activity) |
| Claude image tokens | 53,360 | 10,480 (**−80.4%**) | 12,661 (**−76.3%**) |

All 3 notifications were caught within 33 ms. Two of the three 1 s modals were missed at `balanced`
(peak scores 0.41 and 0.25; they appear with almost no motion vectors); `high_recall` catches one of
them. 1 FPS sees everything here because every element stayed up for ≥ 0.9 s, at ~0.7 s delay and 4–5×
the tokens.

## 03 · Waiting on a long build (`wait_for_visual_change`)

Same trigger logic as `blick-mcp`'s `wait_for_visual_change` (triggers only), versus polling a
screenshot every second.

**Rendered terminal (synthetic), 75 s, 5 output events:**

| | Without Blick (1 FPS) | With Blick |
|---|---|---|
| Agent wake-ups | 75 | 1 |
| Events noticed | **5/5** (median 600 ms) | **0/5** |

**Blick does not notice terminal text appearing.** New lines are intra-coded (no motion vectors), and a
large scroll was encoded as a scene-cut keyframe; raw scores stayed at ~0.05. Its only wake-up came
from the next prompt line. Do not use Blick-Nano 1 alone to watch a terminal for new output.

**Real desktop session (browsing), 244 s, 96 change windows, 60% idle:**

| | Without Blick (1 FPS) | With Blick |
|---|---|---|
| Agent wake-ups | 244 | 105 |
| …while the screen was idle | 143 | **18** |
| Changes noticed within 1.5 s | **96/96** | 60/96 |
| Median time to notice | 433 ms | **100 ms** |
| Claude image tokens | 266,448 | 68,759 (**−74.2%**) |

## 04 · Many streams on one CPU

8 clips (films, F1 onboard, UI and desktop recordings, 720p, 24–50 fps), 15 s each, one process per
stream, one ONNX/OpenCV thread each. "Without Blick" = decode + RGB conversion + `cv2.absdiff`.

| Streams | RGB diff: total FPS | ms/frame | Blick: total FPS | ms/frame | Real-time 30 fps streams (RGB → Blick) |
|---|---|---|---|---|---|
| 1 | 163 | 5.58 | 260 | 3.35 | 5.4 → 8.7 |
| 2 | 288 | 6.10 | 439 | 3.70 | 9.6 → 14.6 |
| 4 | 445 | 7.78 | 690 | 4.51 | 14.8 → 23.0 |
| 8 | 432 | 12.10 | 727 | 6.41 | 14.4 → 24.2 |

Blick sustains **1.5–1.7× the throughput** of an RGB frame-diff watcher and also returns a trigger
decision and ROI box. Both plateau past 4 processes because H.264 decoding dominates. Timings include
process start and model load and vary a few percent between runs.
