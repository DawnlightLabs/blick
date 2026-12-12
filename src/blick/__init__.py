"""Blick: Codec-native peripheral vision for streaming Video-LLMs."""

from __future__ import annotations

from blick.codec import CodecFrameSignals, CodecSignalExtractor
from blick.model import (
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_REPO,
    OPERATING_POINTS,
    BlickNanoSession,
    BlickPrediction,
    download_model,
)
from blick.stream import BlickStream, StreamConfig, TriggerEvent

__all__ = [
    "BlickNanoSession",
    "BlickPrediction",
    "BlickStream",
    "CodecFrameSignals",
    "CodecSignalExtractor",
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_REPO",
    "OPERATING_POINTS",
    "StreamConfig",
    "TriggerEvent",
    "download_model",
]

__version__ = "0.1.0"
