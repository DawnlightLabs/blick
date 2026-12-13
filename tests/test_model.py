from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from conftest import CHECKPOINTS, INT8_ONNX

from blick.codec import CodecSignalExtractor
from blick.model import (
    OPERATING_POINTS,
    BlickPrediction,
    crop_box,
    mask_to_box,
    pad_box,
)

LOCKED_MD5_PREFIX = {
    "blick_nano_v1.0.1_int8.onnx": "a95b1171b1dd",
    "blick_nano_v1.0.1.onnx": "264e506a68f5",
    "blick_nano_v1.0.1.pt": "81eb06430c40",
    "blick_nano_v1.0.1_config.json": "c503ff32ca99",
}


@pytest.mark.parametrize("name,prefix", LOCKED_MD5_PREFIX.items())
def test_locked_checkpoints_unchanged(name, prefix):
    p = CHECKPOINTS / name
    if not p.is_file():
        pytest.skip(f"{name} not present")
    assert hashlib.md5(p.read_bytes()).hexdigest().startswith(prefix)


def test_operating_points_match_config():
    cfg_path = CHECKPOINTS / "blick_nano_v1.0.1_config.json"
    if not cfg_path.is_file():
        pytest.skip("config not present")
    cfg = json.loads(cfg_path.read_text())
    for mode, thr in OPERATING_POINTS.items():
        assert cfg["operating_points"][mode]["thr"] == thr
    assert cfg["noise_gate"]["max_bytes_per_pixel"] == 0.0015


def test_onnx_io_contract(session):
    ins = {i.name: i.shape for i in session.session.get_inputs()}
    outs = [o.name for o in session.session.get_outputs()]
    assert ins == {"spatial_t": [1, 6, 22, 40], "tele_t": [1, 8], "h_in": [2, 1, 384]}
    assert outs == ["p_active", "p_trigger", "roi_mask", "h_out"]


def _run(session, clip):
    session.reset()
    return [session.step_signals(s) for s in CodecSignalExtractor().iter_video(clip)]


def test_matches_reference_inference(session, clip, golden):
    preds = _run(session, clip)
    p_trig = np.array([p.p_trigger for p in preds])
    np.testing.assert_allclose(p_trig, golden["p_trigger"], atol=2e-3)
    np.testing.assert_allclose([p.p_active for p in preds], golden["p_active"], atol=2e-3)
    for thr in OPERATING_POINTS.values():
        np.testing.assert_array_equal(p_trig > thr, golden["p_trigger"] > thr)
    roi_on = np.stack([p.roi_mask > 0.5 for p in preds])
    assert (roi_on != golden["roi_on"]).any(axis=(1, 2)).sum() <= 1
    assert (golden["p_trigger"] > 0.45).sum() > 0, "golden clip must contain triggers"


def test_reset_restores_identical_outputs(session, clip):
    a = [p.p_trigger for p in _run(session, clip)]
    b = [p.p_trigger for p in _run(session, clip)]
    assert a == b


def test_hidden_state_is_recurrent(session, clip):
    frames = list(CodecSignalExtractor().iter_video(clip, cap_seconds=3.5))
    session.reset()
    for f in frames[:-1]:
        session.step_signals(f)
    with_history = session.step_signals(frames[-1]).p_trigger_raw
    session.reset()
    cold = session.step_signals(frames[-1]).p_trigger_raw
    assert with_history != pytest.approx(cold, abs=1e-4)


def test_noise_gate_zeroes_trigger(session):
    session.reset()
    spatial = np.zeros((1, 6, 22, 40), np.float32)
    tele = np.zeros((1, 8), np.float32)  # active_frac_local (index 4) == 0
    gated = session.step(spatial, tele, packet_bytes=10, width=1280, height=720)
    assert gated.p_trigger == 0.0
    session.reset()
    ungated = session.step(spatial, tele)  # no packet info -> gate not applied
    assert ungated.p_trigger == ungated.p_trigger_raw


def test_mask_to_box():
    m = np.zeros((22, 40), np.float32)
    assert mask_to_box(m) == (None, 0.0)
    m[2:6, 10:20] = 0.9
    box, area = mask_to_box(m)
    assert box == (10, 2, 20, 6)
    assert area == pytest.approx((10 / 40) * (4 / 22))


def test_pad_box_adds_15pct_and_clamps():
    # grid box covering x 10..20 (of 40), y 2..6 (of 22) on a 400x220 frame
    assert pad_box((10, 2, 20, 6), 400, 220) == (85, 14, 115 + 100, 66)
    assert pad_box((0, 0, 40, 22), 400, 220) == (0, 0, 400, 220)  # clamped to frame
    assert pad_box((0, 0, 1, 1), 64, 64) is None  # degenerate (< 16 px)


def _pred(box, area):
    return BlickPrediction(0.0, 0.9, 0.9, np.zeros((22, 40), np.float32), box, area)


def test_crop_box_falls_back_to_full_frame():
    assert crop_box(_pred((10, 2, 20, 6), 0.045), 400, 220) == (85, 14, 215, 66)
    assert crop_box(_pred((0, 0, 30, 20), 0.68), 400, 220) == (0, 0, 400, 220)  # area >= 0.45
    assert crop_box(_pred(None, 0.0), 400, 220) == (0, 0, 400, 220)


def test_int8_model_file_used_by_default(session):
    assert session.model_path.name == INT8_ONNX.name
