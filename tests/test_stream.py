from __future__ import annotations

import numpy as np
import pytest

from blick.stream import (
    BURST_OFFSETS_SEC,
    PRESETS,
    BlickWatcher,
    TriggerPolicy,
    screen_capture_command,
)


def select_frames_sdk(p_trig, ts, fps, thr=0.45, max_idle_sec=None, cooldown_sec=0.5):
    """Verbatim benchmark selection (notebook 09), the reference for TriggerPolicy."""
    cooldown = max(1, int(round(cooldown_sec * fps)))  # noqa: RUF046 (verbatim)
    selected, last_trig_idx, last_emit_ts = [], -cooldown, float(ts[0])
    for i in range(1, len(ts)):
        t_val = float(ts[i])
        if p_trig[i] > thr and (i - last_trig_idx) >= cooldown:
            selected.append(i)
            last_trig_idx, last_emit_ts = i, t_val
        elif max_idle_sec is not None and (t_val - last_emit_ts) >= max_idle_sec:
            selected.append(i)
            last_emit_ts = t_val
    return selected


def _policy_select(p, ts, fps, thr, idle, cooldown=0.5):
    pol = TriggerPolicy(thr, cooldown, idle, fps)
    return [i for i in range(len(ts)) if pol.update(i, float(ts[i]), float(p[i]))]


def test_presets_locked():
    assert PRESETS["balanced"].threshold == 0.45
    assert PRESETS["high_recall"].threshold == 0.35
    assert PRESETS["ultra_saver"].threshold == 0.60
    assert (PRESETS["balanced"].cooldown_sec, PRESETS["balanced"].max_idle_sec) == (0.5, 6.0)
    assert (PRESETS["ultra_saver"].cooldown_sec, PRESETS["ultra_saver"].max_idle_sec) == (0.75, 10.0)


@pytest.mark.parametrize("thr", [0.35, 0.45, 0.6, 0.1])
@pytest.mark.parametrize("idle", [None, 6.0, 1.0])
def test_policy_matches_benchmark_selection(golden, thr, idle):
    p, ts = golden["p_trigger"], golden["timestamps"]
    assert _policy_select(p, ts, 30.0, thr, idle) == select_frames_sdk(p, ts, 30.0, thr, idle)


def test_policy_on_random_scores():
    rng = np.random.default_rng(1)
    p = rng.random(2000) ** 3
    ts = np.arange(2000) / 60.0
    for thr, idle, cd in [(0.45, 6.0, 0.5), (0.2, 2.0, 0.75), (0.6, None, 0.5)]:
        assert _policy_select(p, ts, 60.0, thr, idle, cd) == select_frames_sdk(p, ts, 60.0, thr, idle, cd)


def test_policy_rules():
    pol = TriggerPolicy(threshold=0.5, cooldown_sec=0.5, max_idle_sec=2.0, fps=10)
    assert pol.update(0, 0.0, 0.99) is None  # first frame only anchors
    assert pol.update(1, 0.1, 0.50) is None  # strictly greater than threshold
    assert pol.update(2, 0.2, 0.51) == "trigger"
    assert pol.update(3, 0.3, 0.99) is None  # cooldown (5 frames)
    assert pol.update(7, 0.7, 0.99) == "trigger"
    assert pol.update(20, 2.6, 0.0) is None
    assert pol.update(27, 2.7, 0.0) == "heartbeat"  # 2.0 s since last emit


@pytest.fixture(scope="module")
def events(session, clip):
    return list(BlickWatcher(clip, "balanced", session=session))


def test_watcher_selects_benchmark_frames(events, golden):
    expected = select_frames_sdk(golden["p_trigger"], golden["timestamps"], 30.0, 0.45, 6.0)
    assert [e.frame_index for e in events] == expected
    assert all(e.reason == "trigger" for e in events)


def test_watcher_heartbeat(session, clip):
    evs = list(BlickWatcher(clip, "balanced", max_idle_sec=1.0, decode_rgb=False, session=session))
    hbs = [e for e in evs if e.reason == "heartbeat"]
    assert hbs and hbs[0].timestamp_sec == pytest.approx(1.0, abs=0.04)
    assert all(e.frame_rgb is None for e in evs)


def test_roi_crop_matches_box(events):
    ev = events[0]
    x1, y1, x2, y2 = ev.roi_box
    assert ev.cropped and ev.frame_rgb.shape == (384, 704, 3)
    assert ev.roi_crop.shape == (y2 - y1, x2 - x1, 3)
    assert (x2 - x1) * (y2 - y1) < 704 * 384
    np.testing.assert_array_equal(ev.roi_crop, ev.frame_rgb[y1:y2, x1:x2])


def test_no_crop_sends_full_frame(session, clip):
    ev = next(iter(BlickWatcher(clip, crop_roi=False, session=session)))
    assert not ev.cropped and ev.roi_box == (0, 0, 704, 384)
    assert ev.image.shape == (384, 704, 3)


def test_burst_three(session, clip):
    evs = list(BlickWatcher(clip, burst=3, session=session))
    ev = evs[0]
    assert len(ev.burst_frames) == 2 == len(ev.burst_timestamps)
    for t_b, off in zip(ev.burst_timestamps, BURST_OFFSETS_SEC[1:]):
        assert ev.timestamp_sec + off - 1e-6 <= t_b < ev.timestamp_sec + off + 1 / 30 + 1e-6
    assert all(f.shape == ev.roi_crop.shape for f in ev.burst_frames)


def test_burst_cut_short_by_end_of_source(session, clip):
    first = next(iter(BlickWatcher(clip, decode_rgb=False, session=session)))
    evs = list(BlickWatcher(clip, burst=3, cap_seconds=first.timestamp_sec + 0.15, session=session))
    assert evs[-1].frame_index == first.frame_index
    assert len(evs[-1].burst_frames) == 1  # +100 ms captured, +250 ms never arrived


def test_bad_arguments(session, clip):
    with pytest.raises(ValueError, match="preset"):
        BlickWatcher(clip, "fast", session=session)
    with pytest.raises(ValueError, match="burst"):
        BlickWatcher(clip, burst=4, session=session)


def test_to_dict_is_json_safe(events):
    import json

    d = json.loads(json.dumps(events[0].to_dict()))
    assert d["reason"] == "trigger" and len(d["roi_box"]) == 4


@pytest.mark.parametrize(
    "platform,grab",
    [("win32", "gdigrab"), ("darwin", "avfoundation"), ("linux", "x11grab")],
)
def test_screen_capture_command(platform, grab):
    cmd = screen_capture_command(platform=platform)
    assert cmd[0] == "ffmpeg" and grab in cmd
    assert cmd[cmd.index("-c:v") + 1] == "libx264" and cmd[-3:] == ["-flush_packets", "1", "-"]
    assert "zerolatency" in cmd


def test_pipe_reader_streams_without_seek(clip):
    """Screen capture reads an ffmpeg pipe: no seek, and no waiting for a full buffer."""
    import subprocess

    from blick.codec import CodecSignalExtractor
    from blick.stream import _PipeReader

    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(clip), "-c:v", "copy", "-f", "mpegts", "-"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    reader = _PipeReader(proc.stdout)
    assert not hasattr(reader, "seek")
    frames = list(CodecSignalExtractor().iter_video(reader, format="mpegts", fps=30))
    proc.wait(timeout=10)
    assert len(frames) == 240
