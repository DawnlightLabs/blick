"""High-level streaming API: `blick.watch(...)` and `BlickWatcher`.

Turns per-frame Blick-Nano predictions into a sparse stream of `BlickEvent`s:
a `trigger` when something meaningful changes, or a `heartbeat` anchor frame after
`max_idle_sec` of quiet. Selection logic is identical to the v1.0.1 benchmark code.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from blick.codec import CodecFrameSignals, CodecSignalExtractor
from blick.model import BlickNanoSession, PixelBox, crop_box

PresetName = Literal["balanced", "high_recall", "ultra_saver"]
Reason = Literal["trigger", "heartbeat"]


@dataclass(frozen=True, slots=True)
class Preset:
    threshold: float
    cooldown_sec: float
    max_idle_sec: float | None


PRESETS: dict[str, Preset] = {
    "balanced": Preset(threshold=0.45, cooldown_sec=0.5, max_idle_sec=6.0),
    "high_recall": Preset(threshold=0.35, cooldown_sec=0.5, max_idle_sec=6.0),
    "ultra_saver": Preset(threshold=0.60, cooldown_sec=0.75, max_idle_sec=10.0),
}

BURST_OFFSETS_SEC: tuple[float, ...] = (0.0, 0.10, 0.25)  # trigger, +100 ms, +250 ms
SCREEN_FPS: int = 30
SCREEN_MAX_WIDTH: int = 1280


@dataclass(slots=True)
class BlickEvent:
    """A frame Blick decided is worth sending to a VLM."""

    timestamp_sec: float  # seconds since the first frame of the source
    frame_index: int
    score: float  # p_trigger after the noise gate
    reason: Reason
    roi_box: PixelBox  # padded ROI in pixels; the full frame when not worth cropping
    cropped: bool  # True when roi_box is smaller than the frame
    roi_area: float  # tight ROI area as a fraction of the frame (0 if none)
    frame_rgb: np.ndarray | None = None  # (H, W, 3) uint8, full frame
    roi_crop: np.ndarray | None = None  # frame_rgb cropped to roi_box
    burst_frames: list[np.ndarray] = field(default_factory=list)  # follow-ups (+100/+250 ms)
    burst_timestamps: list[float] = field(default_factory=list)  # one per burst frame

    @property
    def image(self) -> np.ndarray | None:
        """What to send downstream: the ROI crop (or full frame when not cropped)."""
        return self.roi_crop if self.roi_crop is not None else self.frame_rgb

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary without pixel data."""
        return {
            "timestamp_sec": round(self.timestamp_sec, 3),
            "frame_index": self.frame_index,
            "score": round(self.score, 4),
            "reason": self.reason,
            "roi_box": list(self.roi_box),
            "cropped": self.cropped,
            "roi_area": round(self.roi_area, 4),
            "burst_timestamps": [round(t, 3) for t in self.burst_timestamps],
        }


class TriggerPolicy:
    """Threshold + cooldown + heartbeat selection, 1:1 with the benchmark `select_frames_sdk`.

    The first frame only anchors the idle clock; it is never emitted.
    """

    def __init__(self, threshold: float, cooldown_sec: float, max_idle_sec: float | None, fps: float):
        self.threshold = threshold
        self.max_idle_sec = max_idle_sec
        self.cooldown_frames = max(1, round(cooldown_sec * fps))
        self._last_trig_idx: int | None = None
        self._last_emit_ts: float | None = None

    def update(self, idx: int, t_sec: float, p_trigger: float) -> Reason | None:
        if self._last_emit_ts is None:
            self._last_emit_ts = t_sec
            self._last_trig_idx = idx - self.cooldown_frames
            return None
        if p_trigger > self.threshold and (idx - self._last_trig_idx) >= self.cooldown_frames:
            self._last_trig_idx = idx
            self._last_emit_ts = t_sec
            return "trigger"
        if self.max_idle_sec is not None and (t_sec - self._last_emit_ts) >= self.max_idle_sec:
            self._last_emit_ts = t_sec
            return "heartbeat"
        return None


def screen_capture_command(fps: int = SCREEN_FPS, max_width: int = SCREEN_MAX_WIDTH,
                           display: str | None = None, platform: str | None = None) -> list[str]:
    """ffmpeg command that captures the desktop and pipes low-latency H.264 (MPEG-TS) to stdout."""
    platform = platform or sys.platform
    if platform.startswith("win"):
        grab = ["-f", "gdigrab", "-framerate", str(fps), "-draw_mouse", "1", "-i", display or "desktop"]
    elif platform == "darwin":
        grab = ["-f", "avfoundation", "-framerate", str(fps), "-capture_cursor", "1",
                "-i", display or "1:none"]
    else:
        grab = ["-f", "x11grab", "-framerate", str(fps), "-i", display or os.environ.get("DISPLAY", ":0.0")]
    return [
        "ffmpeg", "-loglevel", "error", *grab,
        "-vf", f"scale='min({max_width},iw)':-2,format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-g", str(fps * 2),
        "-f", "mpegts", "-flush_packets", "1", "-",
    ]


class _PipeReader:
    """Read-only, non-seekable view of a pipe for PyAV.

    Hides `seek` (Windows pipes raise EINVAL on it) and returns whatever bytes are
    available (`read1`) instead of blocking for a full buffer, which on a quiet screen
    (~200 bytes/frame) would add seconds of latency.
    """

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def read(self, n: int = -1) -> bytes:
        return self._raw.read1(n if n and n > 0 else 65536)


def _to_rgb(sig: CodecFrameSignals) -> np.ndarray:
    return sig.av_frame.to_ndarray(format="rgb24")


def _crop(rgb: np.ndarray, box: PixelBox) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.ascontiguousarray(rgb[y1:y2, x1:x2])


class BlickWatcher:
    """Iterate `BlickEvent`s from a video file, stream URL (rtsp://...) or `"screen"`.

    Example:
        for ev in BlickWatcher("demo.mp4", preset="balanced", burst=3):
            send_to_vlm(ev.image, *ev.burst_frames)
    """

    def __init__(
        self,
        source: str | Path,
        preset: str = "balanced",
        *,
        threshold: float | None = None,
        cooldown_sec: float | None = None,
        max_idle_sec: float | None | Literal["preset"] = "preset",
        burst: int = 1,
        crop_roi: bool = True,
        decode_rgb: bool = True,
        cap_seconds: float | None = None,
        max_wall_sec: float | None = None,
        fps: float | None = None,
        session: BlickNanoSession | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        if not 1 <= burst <= len(BURST_OFFSETS_SEC):
            raise ValueError(f"burst must be 1..{len(BURST_OFFSETS_SEC)}, got {burst}")
        p = PRESETS[preset]
        self.source = source
        self.preset = preset
        self.threshold = p.threshold if threshold is None else threshold
        self.cooldown_sec = p.cooldown_sec if cooldown_sec is None else cooldown_sec
        self.max_idle_sec = p.max_idle_sec if max_idle_sec == "preset" else max_idle_sec
        self.burst = burst
        self.crop_roi = crop_roi
        self.decode_rgb = decode_rgb
        self.cap_seconds = cap_seconds
        self.max_wall_sec = max_wall_sec
        self.fps = fps
        self.session = session or BlickNanoSession(model_path)
        self.stats: dict[str, float] = {}

    def _open(self) -> tuple[Any, dict[str, Any], subprocess.Popen | None]:
        """Return (source for the extractor, extractor kwargs, ffmpeg process if any)."""
        src = str(self.source)
        if src == "screen" or src.startswith("screen:"):
            display = src.split(":", 1)[1] if ":" in src else None
            proc = subprocess.Popen(
                screen_capture_command(display=display),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            opts = {"probesize": "32768", "analyzeduration": "0", "fflags": "nobuffer"}
            return _PipeReader(proc.stdout), {"format": "mpegts", "options": opts, "fps": self.fps or SCREEN_FPS}, proc
        if src.startswith(("rtsp://", "rtsps://")):
            return src, {"options": {"rtsp_transport": "tcp"}, "fps": self.fps}, None
        return self.source, {"fps": self.fps}, None

    def __iter__(self) -> Iterator[BlickEvent]:
        source, kwargs, proc = self._open()
        self.session.reset()
        extractor = CodecSignalExtractor()
        policy: TriggerPolicy | None = None
        pending: list[tuple[BlickEvent, list[float]]] = []  # events waiting on burst frames
        t_first: float | None = None
        t = 0.0
        n = n_trig = n_hb = 0
        wall0 = time.perf_counter()
        try:
            for sig in extractor.iter_video(
                source, cap_seconds=self.cap_seconds, keep_frames=self.decode_rgb, **kwargs
            ):
                if t_first is None:
                    t_first = sig.pts_sec
                    fps = extractor.fps or 30.0
                    policy = TriggerPolicy(self.threshold, self.cooldown_sec, self.max_idle_sec, fps)
                t = sig.pts_sec - t_first
                n += 1
                pred = self.session.step_signals(sig)

                # Fill burst follow-ups for earlier triggers.
                rgb: np.ndarray | None = None
                for ev, targets in pending:
                    while targets and t >= targets[0] - 1e-6:
                        targets.pop(0)
                        if self.decode_rgb:
                            rgb = rgb if rgb is not None else _to_rgb(sig)
                            ev.burst_frames.append(_crop(rgb, ev.roi_box))
                        ev.burst_timestamps.append(t)
                while pending and not pending[0][1]:
                    yield pending.pop(0)[0]

                assert policy is not None
                reason = policy.update(sig.frame_index, t, pred.p_trigger)
                if reason is not None:
                    n_trig += reason == "trigger"
                    n_hb += reason == "heartbeat"
                    ev = self._make_event(sig, t, pred, reason, rgb)
                    targets = [t + o for o in BURST_OFFSETS_SEC[1 : self.burst]]
                    if targets:
                        pending.append((ev, targets))
                    else:
                        yield ev

                if self.max_wall_sec is not None and time.perf_counter() - wall0 > self.max_wall_sec:
                    break
            for ev, _ in pending:  # source ended mid-burst: emit what we have
                yield ev
        finally:
            elapsed = time.perf_counter() - wall0
            self.stats = {
                "frames": n,
                "triggers": n_trig,
                "heartbeats": n_hb,
                "wall_sec": elapsed,
                "ms_per_frame": 1000.0 * elapsed / max(1, n),
                "duration_sec": t,
            }
            if proc is not None:
                proc.kill()
                proc.wait(timeout=5)

    def _make_event(self, sig, t, pred, reason, rgb) -> BlickEvent:
        W, H = sig.width, sig.height
        box = crop_box(pred, W, H) if self.crop_roi else (0, 0, W, H)
        cropped = box != (0, 0, W, H)
        frame_rgb = roi = None
        if self.decode_rgb:
            frame_rgb = rgb if rgb is not None else _to_rgb(sig)
            roi = _crop(frame_rgb, box) if cropped else frame_rgb
        return BlickEvent(
            timestamp_sec=t,
            frame_index=sig.frame_index,
            score=pred.p_trigger,
            reason=reason,
            roi_box=box,
            cropped=cropped,
            roi_area=pred.roi_area,
            frame_rgb=frame_rgb,
            roi_crop=roi,
        )


def watch(source: str | Path, preset: str = "balanced", **kwargs: Any) -> Iterator[BlickEvent]:
    """Yield `BlickEvent`s from a file, stream URL or `"screen"`. See `BlickWatcher`."""
    yield from BlickWatcher(source, preset, **kwargs)


__all__ = [
    "BURST_OFFSETS_SEC",
    "PRESETS",
    "BlickEvent",
    "BlickWatcher",
    "Preset",
    "TriggerPolicy",
    "screen_capture_command",
    "watch",
]
