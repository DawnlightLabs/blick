"""Shared helpers for the before/after examples.

Ground truth here is an offline RGB pixel-diff "teacher": every frame is converted to a
160x90 grayscale image and compared with the previous one. It is a proxy, not human labels,
and the same fixed constants are used for every clip (no per-clip tuning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

TEACHER_SIZE = (160, 90)
TEACHER_THRESHOLD = 2.0  # mean |gray diff| in 0..255 levels
TEACHER_MERGE_GAP_SEC = 0.2

# Claude vision pricing model (platform.claude.com/docs/en/build-with-claude/vision, read 2026-12-13):
# tokens = ceil(w/28) * ceil(h/28); standard tier downscales to <= 1568 px long edge and <= 1568 tokens.
CLAUDE_MAX_EDGE = 1568
CLAUDE_MAX_TOKENS = 1568


def claude_image_tokens(width: int, height: int) -> int:
    """Estimated Claude visual tokens for one image (standard tier, after downscaling)."""
    s = min(1.0, CLAUDE_MAX_EDGE / max(width, height))
    while True:
        w, h = max(1, int(width * s)), max(1, int(height * s))
        tokens = math.ceil(w / 28) * math.ceil(h / 28)
        if tokens <= CLAUDE_MAX_TOKENS:
            return tokens
        s *= 0.995


@dataclass
class Activity:
    ts: np.ndarray  # frame timestamps (s, from first frame)
    diff: np.ndarray  # mean |gray diff| vs previous frame
    width: int
    height: int
    fps: float

    @property
    def duration(self) -> float:
        return float(self.ts[-1]) if len(self.ts) else 0.0


def rgb_activity(path: str | Path, region: tuple[float, float, float, float] | None = None,
                 cap_seconds: float | None = None) -> Activity:
    """Per-frame pixel change. `region` = (x1, y1, x2, y2) in 0..1 to measure only part of the frame."""
    c = av.open(str(path))
    s = c.streams.video[0]
    s.codec_context.thread_type = "AUTO"
    W, H = s.codec_context.width, s.codec_context.height
    fps = float(s.average_rate or 30)
    prev, ts, diff, t0 = None, [], [], None
    for f in c.decode(s):
        t = float(f.time)
        t0 = t if t0 is None else t0
        if cap_seconds is not None and t - t0 > cap_seconds:
            break
        g = f.reformat(width=TEACHER_SIZE[0], height=TEACHER_SIZE[1], format="gray").to_ndarray()
        g = g.astype(np.float32)
        if region is not None:
            x1, y1, x2, y2 = region
            g = g[int(y1 * g.shape[0]):int(y2 * g.shape[0]), int(x1 * g.shape[1]):int(x2 * g.shape[1])]
        diff.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
        ts.append(t - t0)
    c.close()
    return Activity(np.array(ts), np.array(diff), W, H, fps)


def activity_windows(act: Activity, threshold: float = TEACHER_THRESHOLD,
                     merge_gap: float = TEACHER_MERGE_GAP_SEC) -> list[tuple[float, float]]:
    """Contiguous (start, end) seconds where the teacher sees change, small gaps merged."""
    on = act.diff > threshold
    wins: list[list[float]] = []
    for t, active in zip(act.ts, on):
        if not active:
            continue
        if wins and t - wins[-1][1] <= merge_gap:
            wins[-1][1] = float(t)
        else:
            wins.append([float(t), float(t)])
    return [(a, b) for a, b in wins]


def one_fps_times(duration: float) -> list[float]:
    """Timestamps a 1 FPS sampler would send (0, 1, 2, ... s)."""
    return [float(k) for k in range(math.floor(duration) + 1)]


def frames_in(times: list[float], start: float, end: float, slack: float = 0.0) -> int:
    return sum(1 for t in times if start <= t <= end + slack)


def pct(n: float, d: float) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "n/a"


def table(rows: list[tuple[str, str, str]], head: tuple[str, str, str] = ("", "Without Blick", "With Blick")) -> str:
    w0 = max(len(r[0]) for r in [head, *rows])
    w1 = max(len(r[1]) for r in [head, *rows])
    lines = [f"{head[0]:<{w0}}  {head[1]:>{w1}}  {head[2]}", "-" * (w0 + w1 + 16)]
    lines += [f"{a:<{w0}}  {b:>{w1}}  {c}" for a, b, c in rows]
    return "\n".join(lines)
