"""Compressed-domain H.264 codec signal extraction via PyAV (`extract_codec_signals_v3`).

This is a 1:1 port of the v1.0.1 reference extractor used for training and every
published benchmark. Do not change constants or operation order without re-validating
against the checkpoint: the model silently degrades on mismatched features.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

SPATIAL_GRID_SHAPE: tuple[int, int] = (22, 40)  # (rows, cols) the model expects
SPATIAL_CHANNELS: int = 6  # dx, dy, mag, local dx, local dy, local active mask
TELEMETRY_DIM: int = 8
TELEMETRY_FEATURES: tuple[str, ...] = (
    "b_rel_causal",
    "b_delta",
    "is_iframe",
    "is_bframe",
    "active_frac_local",
    "gm_mag",
    "log_fps_ratio",
    "log_bpp",
)
EMA_ALPHA: float = 0.05
MIN_PB_EMA_FLOOR: float = 6.5
MV_ACTIVE_THRESHOLD: float = 0.12
GLOBAL_MOTION_ACTIVE_FRAC: float = 0.35
NOISE_GATE_MAX_BYTES_PER_PIXEL: float = 0.0015

_GRID_H, _GRID_W = SPATIAL_GRID_SHAPE


class UnsupportedCodecError(ValueError):
    """Raised when a video stream is not H.264 (motion vectors are H.264-specific here)."""


@dataclass(slots=True)
class CodecFrameSignals:
    """Normalized codec-domain features for one H.264 frame, extracted without RGB work."""

    frame_index: int
    pts_sec: float
    packet_bytes: int
    width: int
    height: int
    frame_type: str  # "I" | "P" | "B"
    active_frac_local: float
    spatial_t: np.ndarray  # shape (1, 6, 22, 40), float32
    tele_t: np.ndarray  # shape (1, 8), float32
    av_frame: Any = None  # decoded av.VideoFrame; convert to RGB only when needed

    @property
    def is_iframe(self) -> bool:
        return self.frame_type == "I"

    @property
    def is_bframe(self) -> bool:
        return self.frame_type == "B"

    @property
    def is_noise(self) -> bool:
        """v1.0.1 noise gate: near-empty packet and no local motion -> never a trigger."""
        return is_noise_frame(self.packet_bytes, self.width, self.height, self.active_frac_local)


def is_noise_frame(packet_bytes: float, width: int, height: int, active_frac_local: float) -> bool:
    return (float(packet_bytes) / max(1, width * height)) < NOISE_GATE_MAX_BYTES_PER_PIXEL and (
        float(active_frac_local) == 0.0
    )


def resize_grid(grid: np.ndarray) -> np.ndarray:
    """Resize an MV grid to 22x40 with OpenCV INTER_LINEAR, exactly as in training.

    OpenCV is used (not a numpy re-implementation) because the INT8 model amplifies
    ~1e-5 rounding differences into flipped ROI cells on some frames.
    """
    if grid.shape[:2] == SPATIAL_GRID_SHAPE:
        return grid
    return cv2.resize(grid, (_GRID_W, _GRID_H), interpolation=cv2.INTER_LINEAR)


def _pict_type_char(pict_type: Any) -> str:
    name = getattr(pict_type, "name", None)
    if name:
        return name[0].upper()
    try:
        return {1: "I", 2: "P", 3: "B"}.get(int(pict_type), str(pict_type))
    except (TypeError, ValueError):
        return str(pict_type)


def _mv_grid(mv_sd: Any, grid_w: int, grid_h: int) -> np.ndarray:
    """Scatter sign-aligned macroblock MVs onto a (grid_h, grid_w, 2) grid; L0 wins over L1."""
    grid = np.zeros((grid_h, grid_w, 2), dtype=np.float32)
    if mv_sd is None or len(mv_sd) == 0:
        return grid
    mvs = mv_sd.to_ndarray()
    scale = mvs["motion_scale"].astype(np.float32)
    safe_scale = np.where(scale > 0, scale, 1.0)
    raw_dx = np.where(scale > 0, mvs["motion_x"] / safe_scale, mvs["dst_x"] - mvs["src_x"])
    raw_dy = np.where(scale > 0, mvs["motion_y"] / safe_scale, mvs["dst_y"] - mvs["src_y"])
    raw_dx, raw_dy = raw_dx.astype(np.float32), raw_dy.astype(np.float32)
    gx = np.clip(mvs["dst_x"] // 16, 0, grid_w - 1)
    gy = np.clip(mvs["dst_y"] // 16, 0, grid_h - 1)
    l1 = mvs["source"] > 0
    raw_dx = np.where(l1, -raw_dx, raw_dx)
    raw_dy = np.where(l1, -raw_dy, raw_dy)
    for sel in (l1, ~l1):  # L1 first, then L0 overwrites (reference order)
        if sel.any():
            grid[gy[sel], gx[sel], 0] = raw_dx[sel]
            grid[gy[sel], gx[sel], 1] = raw_dy[sel]
    return grid


def open_h264(
    source: str | Path | Any,
    format: str | None = None,
    options: dict[str, str] | None = None,
) -> tuple[Any, Any]:
    """Open a container and return `(container, video_stream)` with MV export enabled.

    `source` is a path, a URL (rtsp://, http://...) or a readable binary file object
    (e.g. an ffmpeg stdout pipe). Raises `UnsupportedCodecError` if it is not H.264.
    """
    target = str(source) if isinstance(source, (str, Path)) else source
    container = av.open(target, format=format, options=options or {})
    if not container.streams.video:
        container.close()
        raise UnsupportedCodecError(f"No video stream found in {source!r}.")
    stream = container.streams.video[0]
    codec = stream.codec_context.name
    if codec != "h264":
        container.close()
        raise UnsupportedCodecError(
            f"Blick reads H.264 motion vectors, but {source!r} is {codec!r}. "
            f"Convert it first with `blick.codec.transcode_to_h264(src, dst)` or:\n"
            f'  ffmpeg -i "{source}" -c:v libx264 -preset veryfast -crf 23 -an out_h264.mp4'
        )
    flags2 = av.codec.context.Flags2
    stream.codec_context.flags2 |= int(getattr(flags2, "export_mvs", 0x10000000))
    stream.codec_context.options = {"flags2": "+export_mvs"}
    return container, stream


def transcode_to_h264(src: str | Path, dst: str | Path, crf: int = 23) -> Path:
    """Re-encode any video to H.264 MP4 with ffmpeg (stream-copies when already H.264)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; install it to convert non-H.264 video.")
    probe = av.open(str(src))
    try:
        is_h264 = bool(probe.streams.video) and probe.streams.video[0].codec_context.name == "h264"
    finally:
        probe.close()
    vcodec = ["-c:v", "copy"] if is_h264 else ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), *vcodec, "-an", str(dst)]
    subprocess.run(cmd, check=True)
    return Path(dst)


class CodecSignalExtractor:
    """Stateful causal H.264 motion-vector + bitrate telemetry extractor.

    Holds the per-stream causal state (separate packet-size EMAs for I and P/B frames,
    previous log-bytes). Call `reset()` between independent streams.
    """

    def __init__(self, ema_alpha: float = EMA_ALPHA, ema_pb_floor: float = MIN_PB_EMA_FLOOR) -> None:
        self.ema_alpha = ema_alpha
        self.ema_pb_floor = ema_pb_floor
        self.fps: float | None = None  # set once a source is opened
        self.reset()

    def reset(self) -> None:
        self._ema_i: float | None = None
        self._ema_pb: float | None = None
        self._prev_log_b: float | None = None

    def iter_video(
        self,
        source: str | Path | Any,
        cap_seconds: float | None = None,
        fps: float | None = None,
        format: str | None = None,
        options: dict[str, str] | None = None,
        keep_frames: bool = False,
    ) -> Iterator[CodecFrameSignals]:
        """Yield per-frame codec signals from an H.264 file path or stream URL.

        `fps` overrides the container rate (useful for live pipes that report none).
        `keep_frames=True` attaches the decoded `av.VideoFrame` for later RGB conversion.
        """
        self.reset()
        container, stream = open_h264(source, format=format, options=options)
        try:
            yield from self._iter(container, stream, cap_seconds, fps, keep_frames)
        finally:
            container.close()

    def _iter(self, container, stream, cap_seconds, fps_override, keep_frames):
        cctx = stream.codec_context
        W, H = int(cctx.width), int(cctx.height)
        grid_w, grid_h = max(1, W // 16), max(1, H // 16)
        fps = float(fps_override or stream.average_rate or stream.base_rate or 30.0)
        self.fps = fps
        sx, sy = _GRID_W / grid_w, _GRID_H / grid_h
        fps_scale = fps / 30.0
        log_fps_ratio = float(np.clip(np.log2(max(fps, 1e-3) / 30.0), -1.5, 1.5))
        n_pixels = float(max(1, W * H))
        alpha, floor = self.ema_alpha, self.ema_pb_floor
        mv_type = av.sidedata.sidedata.Type.MOTION_VECTORS
        pts_to_size: dict[int, int] = {}
        idx = 0

        for packet in container.demux(stream):
            if packet.pts is not None:
                pts_to_size[packet.pts] = packet.size
            for frame in packet.decode():
                t_sec = float(frame.time) if frame.time is not None else idx / fps
                if cap_seconds is not None and t_sec > cap_seconds:
                    return
                f_bytes = int(pts_to_size.pop(frame.pts, packet.size))
                ftype = _pict_type_char(frame.pict_type)
                is_i = 1.0 if ftype == "I" else 0.0
                is_b = 1.0 if ftype == "B" else 0.0

                grid = resize_grid(_mv_grid(frame.side_data.get(mv_type), grid_w, grid_h))
                dx = np.clip((grid[:, :, 0] * sx * fps_scale) / 16.0, -4.0, 4.0).astype(np.float32)
                dy = np.clip((grid[:, :, 1] * sy * fps_scale) / 16.0, -4.0, 4.0).astype(np.float32)
                mag = np.hypot(dx, dy).astype(np.float32)

                active_raw = mag > MV_ACTIVE_THRESHOLD
                if float(active_raw.mean()) > GLOBAL_MOTION_ACTIVE_FRAC:
                    gm_x, gm_y = float(np.median(dx[active_raw])), float(np.median(dy[active_raw]))
                else:
                    gm_x, gm_y = 0.0, 0.0
                ldx = (dx - gm_x).astype(np.float32)
                ldy = (dy - gm_y).astype(np.float32)
                lmask = (np.hypot(ldx, ldy) > MV_ACTIVE_THRESHOLD).astype(np.float32)
                active_frac_local = float(lmask.mean())
                gm_mag = float(np.clip(np.hypot(gm_x, gm_y), 0.0, 4.0))

                log_b = float(np.log1p(max(0, f_bytes)))
                if is_i > 0.5:
                    if self._ema_i is None:
                        self._ema_i = log_b
                    b_rel = float(np.clip((log_b - self._ema_i) / 3.0, -2.0, 4.0))
                    self._ema_i = (1.0 - alpha) * self._ema_i + alpha * log_b
                else:
                    # Reference quirk kept verbatim: first P/B frame seeds at max(floor, log_b).
                    self._ema_pb = (
                        max(floor, log_b) if self._ema_pb is None else max(floor, self._ema_pb)
                    )
                    b_rel = float(np.clip((log_b - self._ema_pb) / 3.0, -2.0, 4.0))
                    self._ema_pb = max(floor, (1.0 - alpha) * self._ema_pb + alpha * log_b)
                b_delta = (
                    0.0
                    if self._prev_log_b is None
                    else float(np.clip((log_b - self._prev_log_b) / 3.0, -3.0, 3.0))
                )
                self._prev_log_b = log_b
                log_bpp = float(np.clip(np.log1p((f_bytes / n_pixels) * 1000.0) / 3.0, 0.0, 4.0))

                spatial = np.stack([dx, dy, mag, ldx, ldy, lmask], axis=0)[None].astype(np.float32)
                tele = np.array(
                    [[b_rel, b_delta, is_i, is_b, active_frac_local, gm_mag, log_fps_ratio, log_bpp]],
                    dtype=np.float32,
                )
                yield CodecFrameSignals(
                    frame_index=idx,
                    pts_sec=t_sec,
                    packet_bytes=f_bytes,
                    width=W,
                    height=H,
                    frame_type=ftype,
                    active_frac_local=active_frac_local,
                    spatial_t=spatial,
                    tele_t=tele,
                    av_frame=frame if keep_frames else None,
                )
                idx += 1


def extract_codec_signals_v3(
    video_path: str | Path,
    cap_seconds: float | None = None,
    ema_alpha: float = EMA_ALPHA,
    ema_pb_floor: float = MIN_PB_EMA_FLOOR,
) -> dict[str, Any]:
    """Batch extraction with the same return layout as the v1.0.1 reference notebook."""
    container, stream = open_h264(video_path)
    W, H = int(stream.codec_context.width), int(stream.codec_context.height)
    fps = float(stream.average_rate or stream.base_rate or 30.0)
    container.close()

    ext = CodecSignalExtractor(ema_alpha=ema_alpha, ema_pb_floor=ema_pb_floor)
    t0 = time.perf_counter()
    frames = list(ext.iter_video(video_path, cap_seconds=cap_seconds))
    elapsed = time.perf_counter() - t0
    if not frames:
        raise ValueError(f"No decodable frames in {video_path!r}.")
    return {
        "spatial": np.concatenate([f.spatial_t for f in frames]).astype(np.float32),
        "tele": np.concatenate([f.tele_t for f in frames]).astype(np.float32),
        "pkt_bytes": np.array([f.packet_bytes for f in frames], dtype=np.float32),
        "frame_types": np.array([f.frame_type for f in frames]),
        "timestamps": np.array([f.pts_sec for f in frames], dtype=np.float32),
        "fps": fps,
        "width": W,
        "height": H,
        "extract_sec": elapsed,
    }
