"""ONNX Runtime streaming inference wrapper for Blick-Nano 1 (checkpoint files tagged v1.0.1)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from blick.codec import NOISE_GATE_MAX_BYTES_PER_PIXEL, CodecFrameSignals, is_noise_frame

DEFAULT_MODEL_REPO: str = "DawnlightLabs/blick-nano"
DEFAULT_MODEL_FILENAME: str = "blick_nano_v1.0.1_int8.onnx"
DEFAULT_CONFIG_FILENAME: str = "blick_nano_v1.0.1_config.json"

GRU_NUM_LAYERS: int = 2
GRU_HIDDEN_DIM: int = 384
MASK_THRESHOLD: float = 0.5
ROI_PADDING_FRAC: float = 0.15
MAX_ROI_AREA_FOR_CROP: float = 0.45
MIN_CROP_PX: int = 16

OperatingMode = Literal["high_recall", "balanced", "ultra_saver"]

OPERATING_POINTS: dict[OperatingMode, float] = {
    "high_recall": 0.35,
    "balanced": 0.45,
    "ultra_saver": 0.60,
}

GridBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in 40x22 grid cells, exclusive end
PixelBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame pixels, exclusive end


@dataclass(slots=True)
class BlickPrediction:
    """Single-step streaming output from Blick-Nano."""

    p_active: float
    p_trigger: float  # after the noise gate
    p_trigger_raw: float  # model output before the noise gate
    roi_mask: np.ndarray  # (22, 40) float32 in [0, 1]
    roi_box_grid: GridBox | None  # tight box around mask > 0.5
    roi_area: float  # fraction of the frame covered by roi_box_grid (0 if none)

    @property
    def use_crop(self) -> bool:
        """Crop only for small, real ROIs; large boxes fall back to the full frame."""
        return self.roi_box_grid is not None and 0.0 < self.roi_area < MAX_ROI_AREA_FOR_CROP


def mask_to_box(mask: np.ndarray, threshold: float = MASK_THRESHOLD) -> tuple[GridBox | None, float]:
    """Tight grid box around `mask > threshold` and its area fraction (reference logic)."""
    on = mask > threshold
    if not on.any():
        return None, 0.0
    ys, xs = np.where(on)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    h, w = mask.shape
    return (x1, y1, x2, y2), ((x2 - x1) / w) * ((y2 - y1) / h)


def pad_box(
    box_grid: GridBox,
    width: int,
    height: int,
    margin: float = ROI_PADDING_FRAC,
    grid_w: int = 40,
    grid_h: int = 22,
) -> PixelBox | None:
    """Grid box -> padded pixel box (+margin per side). None if the result is degenerate."""
    x1, y1, x2, y2 = box_grid
    nx1, ny1, nx2, ny2 = x1 / grid_w, y1 / grid_h, x2 / grid_w, y2 / grid_h
    bw, bh = nx2 - nx1, ny2 - ny1
    px1 = max(0, math.floor((nx1 - margin * bw) * width))
    py1 = max(0, math.floor((ny1 - margin * bh) * height))
    px2 = min(width, math.ceil((nx2 + margin * bw) * width))
    py2 = min(height, math.ceil((ny2 + margin * bh) * height))
    if px2 <= px1 + MIN_CROP_PX or py2 <= py1 + MIN_CROP_PX:
        return None
    return px1, py1, px2, py2


def crop_box(pred: BlickPrediction, width: int, height: int) -> PixelBox:
    """Pixel box to send downstream: padded ROI when worth cropping, else the full frame."""
    if pred.use_crop:
        box = pad_box(pred.roi_box_grid, width, height)  # type: ignore[arg-type]
        if box is not None:
            return box
    return 0, 0, width, height


def _local_checkpoint(filename: str) -> Path | None:
    """Repo checkout fallback: `<repo>/checkpoints/<filename>` (for editable installs)."""
    p = Path(__file__).resolve().parents[2] / "checkpoints" / filename
    return p if p.is_file() else None


def download_model(
    repo_id: str = DEFAULT_MODEL_REPO,
    filename: str = DEFAULT_MODEL_FILENAME,
    revision: str | None = None,
) -> Path:
    """Download a Blick-Nano file from Hugging Face Hub into the local HF cache."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    if model_path is not None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"Blick model not found: {p}")
        return p
    return _local_checkpoint(DEFAULT_MODEL_FILENAME) or download_model()


def load_config(model_path: Path | None = None) -> dict[str, Any]:
    """Load the checkpoint config next to the model, else from the HF repo."""
    if model_path is not None:
        sibling = model_path.parent / DEFAULT_CONFIG_FILENAME
        if sibling.is_file():
            return json.loads(sibling.read_text(encoding="utf-8"))
    p = _local_checkpoint(DEFAULT_CONFIG_FILENAME) or download_model(filename=DEFAULT_CONFIG_FILENAME)
    return json.loads(Path(p).read_text(encoding="utf-8"))


class BlickNanoSession:
    """Stateful CPU ONNX Runtime session holding the 2-layer causal GRU hidden state."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
        intra_op_num_threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        self.model_path = resolve_model_path(model_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_op_num_threads
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=providers or ["CPUExecutionProvider"]
        )
        self.h_state = np.zeros((GRU_NUM_LAYERS, 1, GRU_HIDDEN_DIM), dtype=np.float32)
        self._warmup()

    def _warmup(self) -> None:
        zeros_s = np.zeros((1, 6, 22, 40), dtype=np.float32)
        zeros_t = np.zeros((1, 8), dtype=np.float32)
        self._run(zeros_s, zeros_t)
        self.reset()

    def reset(self) -> None:
        """Zero the causal GRU hidden state between independent streams."""
        self.h_state = np.zeros((GRU_NUM_LAYERS, 1, GRU_HIDDEN_DIM), dtype=np.float32)

    reset_state = reset  # backwards-compatible alias

    def _run(self, spatial_t: np.ndarray, tele_t: np.ndarray):
        pa, pt, rm, h = self.session.run(
            None, {"spatial_t": spatial_t, "tele_t": tele_t, "h_in": self.h_state}
        )
        self.h_state = h
        return pa, pt, rm

    def step(
        self,
        spatial_t: np.ndarray,
        tele_t: np.ndarray,
        packet_bytes: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> BlickPrediction:
        """Advance one frame. Pass packet_bytes/width/height to apply the noise gate."""
        pa, pt, rm = self._run(
            np.ascontiguousarray(spatial_t, dtype=np.float32),
            np.ascontiguousarray(tele_t, dtype=np.float32),
        )
        p_raw = float(pt[0])
        p_trig = p_raw
        if (
            packet_bytes is not None
            and width
            and height
            and is_noise_frame(packet_bytes, width, height, float(tele_t[0, 4]))
        ):
            p_trig = 0.0
        mask = np.clip(rm[0, 0], 0.0, 1.0).astype(np.float32)
        box, area = mask_to_box(mask)
        return BlickPrediction(
            p_active=float(pa[0]),
            p_trigger=p_trig,
            p_trigger_raw=p_raw,
            roi_mask=mask,
            roi_box_grid=box,
            roi_area=area,
        )

    def step_signals(self, sig: CodecFrameSignals) -> BlickPrediction:
        """Advance one frame from extractor output (noise gate always applied)."""
        return self.step(sig.spatial_t, sig.tele_t, sig.packet_bytes, sig.width, sig.height)


__all__ = [
    "DEFAULT_CONFIG_FILENAME",
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_REPO",
    "MAX_ROI_AREA_FOR_CROP",
    "NOISE_GATE_MAX_BYTES_PER_PIXEL",
    "OPERATING_POINTS",
    "ROI_PADDING_FRAC",
    "BlickNanoSession",
    "BlickPrediction",
    "crop_box",
    "download_model",
    "load_config",
    "mask_to_box",
    "pad_box",
    "resolve_model_path",
]
