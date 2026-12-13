from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from blick.codec import (
    TELEMETRY_FEATURES,
    CodecSignalExtractor,
    UnsupportedCodecError,
    extract_codec_signals_v3,
    is_noise_frame,
    transcode_to_h264,
)


def test_shapes_and_dtypes(clip):
    frames = list(CodecSignalExtractor().iter_video(clip, cap_seconds=1.0))
    assert len(frames) == 31  # t = 0.0 .. 1.0 inclusive at 30 fps
    f = frames[5]
    assert f.spatial_t.shape == (1, 6, 22, 40) and f.spatial_t.dtype == np.float32
    assert f.tele_t.shape == (1, 8) and f.tele_t.dtype == np.float32
    assert len(TELEMETRY_FEATURES) == 8
    assert (f.width, f.height) == (704, 384)
    assert frames[0].frame_type == "I"


def test_matches_reference_extractor(clip, golden):
    sig = extract_codec_signals_v3(clip)
    assert sig["spatial"].shape == golden["spatial"].shape
    np.testing.assert_allclose(sig["spatial"], golden["spatial"], atol=1e-5)
    np.testing.assert_allclose(sig["tele"], golden["tele"], atol=1e-6)
    np.testing.assert_array_equal(sig["pkt_bytes"], golden["pkt_bytes"])
    np.testing.assert_array_equal(sig["timestamps"], golden["timestamps"])


def test_extractor_state_resets_between_runs(clip):
    ext = CodecSignalExtractor()
    a = np.concatenate([f.tele_t for f in ext.iter_video(clip, cap_seconds=2.0)])
    b = np.concatenate([f.tele_t for f in ext.iter_video(clip, cap_seconds=2.0)])
    np.testing.assert_array_equal(a, b)


def test_keep_frames_attaches_decoded_frame(clip):
    f = next(iter(CodecSignalExtractor().iter_video(clip, keep_frames=True)))
    assert f.av_frame.to_ndarray(format="rgb24").shape == (384, 704, 3)


def test_noise_gate_rule():
    w, h = 1280, 720
    limit = 0.0015 * w * h
    assert is_noise_frame(limit - 1, w, h, 0.0)
    assert not is_noise_frame(limit + 1, w, h, 0.0)  # enough bytes
    assert not is_noise_frame(limit - 1, w, h, 0.01)  # local motion present


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_non_h264_raises_and_transcode_fixes(clip, tmp_path):
    mpeg4 = tmp_path / "clip_mpeg4.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-t", "1", "-c:v", "mpeg4", str(mpeg4)],
        check=True,
    )
    with pytest.raises(UnsupportedCodecError, match="libx264"):
        list(CodecSignalExtractor().iter_video(mpeg4))
    fixed = transcode_to_h264(mpeg4, tmp_path / "fixed.mp4")
    assert len(list(CodecSignalExtractor().iter_video(fixed))) > 20
