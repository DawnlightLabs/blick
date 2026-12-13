"""Shared fixtures.

`tests/data/synthetic_h264.mp4` (704x384, 30 fps, 8 s) was generated with:

    ffmpeg -f lavfi -i "smptehdbars=s=704x384:r=30:d=8" -f lavfi -i "mandelbrot=s=240x160:r=30" \
      -filter_complex "[0]noise=alls=6:allf=u[bg];[bg][1]overlay=x='60+t*60':y=120:\
    enable='between(t,2.5,4.5)':shortest=1,drawbox=x=480:y=310:w=180:h=50:color=0xE5484D:\
    t=fill:enable='between(t,6,6.4)'" -t 8 -c:v libx264 -preset medium -crf 30 \
      -pix_fmt yuv420p -g 60 synthetic_h264.mp4

`synthetic_h264_ref_v101.npz` holds the outputs of the verbatim v1.0.1 reference notebook
code (extract_codec_signals_v3 + run_full_blick_inference) on that clip. It is the parity
golden: the SDK must reproduce it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
CHECKPOINTS = ROOT / "checkpoints"
INT8_ONNX = CHECKPOINTS / "blick_nano_v1.0.1_int8.onnx"


@pytest.fixture(scope="session")
def clip() -> Path:
    return DATA / "synthetic_h264.mp4"


@pytest.fixture(scope="session")
def golden() -> dict[str, np.ndarray]:
    with np.load(DATA / "synthetic_h264_ref_v101.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def session():
    if not INT8_ONNX.is_file():
        pytest.skip("checkpoints/blick_nano_v1.0.1_int8.onnx not present")
    from blick.model import BlickNanoSession

    return BlickNanoSession(INT8_ONNX)
