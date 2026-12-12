"""Streaming trigger, cooldown, noise gate, heartbeat, and ROI crop orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from PIL import Image

from blick.model import OperatingMode


@dataclass(slots=True)
class StreamConfig:
    """Runtime policy governing when Blick forwards a frame to a downstream VLM."""

    mode: OperatingMode = "balanced"
    threshold: float | None = None
    cooldown_sec: float = 0.5
    max_idle_sec: float | None = 6.0
    max_noise_bpp_bytes_per_pixel: float = 0.0015
    roi_padding_frac: float = 0.15
    max_roi_area_for_crop: float = 0.45


@dataclass(slots=True)
class TriggerEvent:
    """Selected frame (full or ROI-cropped) emitted by `BlickStream`."""

    frame_index: int
    timestamp_sec: float
    reason: str  # "trigger" | "heartbeat"
    p_trigger: float
    p_active: float
    roi_box_px: tuple[int, int, int, int] | None
    roi_area_frac: float
    image: Image.Image | None = None


class BlickStream:
    """High-level peripheral vision gate for recorded videos and live RTSP/desktop streams."""

    def __init__(self, config: StreamConfig | None = None) -> None:
        self.config = config or StreamConfig()

    def iter_events(self, source: str, decode_keyframes: bool = True) -> Iterator[TriggerEvent]:
        """Yield triggered and heartbeat events from a video file or stream."""
        raise NotImplementedError("BlickStream.iter_events is not implemented yet.")
