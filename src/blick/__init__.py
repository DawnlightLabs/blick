"""Blick: Codec-native peripheral vision for streaming Video-LLMs."""

from __future__ import annotations

from blick.codec import (
    CodecFrameSignals,
    CodecSignalExtractor,
    UnsupportedCodecError,
    extract_codec_signals_v3,
    transcode_to_h264,
)
from blick.model import (
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_REPO,
    OPERATING_POINTS,
    BlickNanoSession,
    BlickPrediction,
    crop_box,
    download_model,
)
from blick.sheet import ContactSheet
from blick.stream import PRESETS, BlickEvent, BlickWatcher, watch

__all__ = [
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_REPO",
    "OPERATING_POINTS",
    "PRESETS",
    "BlickEvent",
    "BlickNanoSession",
    "BlickPrediction",
    "BlickWatcher",
    "CodecFrameSignals",
    "CodecSignalExtractor",
    "ContactSheet",
    "UnsupportedCodecError",
    "crop_box",
    "download_model",
    "extract_codec_signals_v3",
    "transcode_to_h264",
    "watch",
]

__version__ = "1.0.0"
