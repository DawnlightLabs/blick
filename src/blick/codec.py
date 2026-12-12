"""Compressed-domain H.264 codec signal extraction via PyAV (`extract_codec_signals_v3`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

SPATIAL_GRID_SHAPE: tuple[int, int] = (22, 40)
SPATIAL_CHANNELS: int = 6
TELEMETRY_DIM: int = 8
EMA_ALPHA: float = 0.05
MIN_PB_EMA_FLOOR: float = 6.5


@dataclass(slots=True)
class CodecFrameSignals:
    """Normalized codec-domain features extracted from one H.264 frame without full RGB work."""

    frame_index: int
    pts_sec: float
    packet_bytes: int
    width: int
    height: int
    is_iframe: bool
    is_bframe: bool
    active_frac_local: float
    spatial_t: np.ndarray  # shape: (1, 6, 22, 40), dtype: float32
    tele_t: np.ndarray     # shape: (1, 8), dtype: float32


class CodecSignalExtractor:
    """Stateful causal H.264 motion-vector + bitrate telemetry extractor.

    Extracts L0/L1 sign-aligned macroblock motion vectors (`AV_FRAME_DATA_MOTION_VECTORS`),
    applies FPS normalization and global-motion subtraction, and maintains separate
    causal packet-size EMAs for I-frames and P/B-frames (`ema_pb >= 6.5`).
    """

    def __init__(self, fps: float | None = None) -> None:
        self.fps = fps
        self.reset()

    def reset(self) -> None:
        """Reset causal EMA and inter-frame telemetry state."""
        self._ema_i: float | None = None
        self._ema_pb: float | None = None
        self._prev_log_bytes: float | None = None

    def iter_video(self, path: str) -> Iterator[CodecFrameSignals]:
        """Yield per-frame codec signals from an H.264 container path or stream URL."""
        raise NotImplementedError("CodecSignalExtractor.iter_video is not implemented yet.")
