"""ONNX Runtime streaming inference wrapper for Blick-Nano v1.0.1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

DEFAULT_MODEL_REPO: str = "DawnlightLabs/blick-nano"
DEFAULT_MODEL_FILENAME: str = "blick_nano_v1.0.1_int8.onnx"
DEFAULT_CONFIG_FILENAME: str = "blick_nano_v1.0.1_config.json"

GRU_NUM_LAYERS: int = 2
GRU_HIDDEN_DIM: int = 384

OperatingMode = Literal["high_recall", "balanced", "ultra_saver"]

OPERATING_POINTS: dict[OperatingMode, float] = {
    "high_recall": 0.35,
    "balanced": 0.45,
    "ultra_saver": 0.60,
}


@dataclass(slots=True)
class BlickPrediction:
    """Single-step streaming output from Blick-Nano."""

    p_active: float
    p_trigger: float
    roi_mask: np.ndarray  # shape: (22, 40), dtype: float32
    roi_box_norm: tuple[float, float, float, float] | None


def download_model(
    repo_id: str = DEFAULT_MODEL_REPO,
    filename: str = DEFAULT_MODEL_FILENAME,
    revision: str | None = None,
) -> Path:
    """Download a Blick-Nano checkpoint from Hugging Face Hub into the local cache."""
    raise NotImplementedError("download_model is not implemented yet.")


class BlickNanoSession:
    """Stateful CPU ONNX Runtime session holding the 2-layer causal GRU hidden state."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.providers = providers or ["CPUExecutionProvider"]
        self.h_state = np.zeros((GRU_NUM_LAYERS, 1, GRU_HIDDEN_DIM), dtype=np.float32)

    def reset_state(self) -> None:
        """Zero out the causal GRU hidden state between independent streams."""
        self.h_state.fill(0.0)

    def step(self, spatial_t: np.ndarray, tele_t: np.ndarray) -> BlickPrediction:
        """Advance one frame `(spatial_t, tele_t, h_in) -> (p_active, p_trigger, roi_mask, h_out)`."""
        raise NotImplementedError("BlickNanoSession.step is not implemented yet.")
