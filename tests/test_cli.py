from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from blick.cli import main


@pytest.mark.parametrize("argv", [["--help"], ["inspect", "--help"], ["watch", "--help"], ["bench", "--help"]])
def test_help(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    assert "usage: blick" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "inspect" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("blick") is None, reason="package not installed")
def test_console_script_entry_point():
    out = subprocess.run(["blick", "--help"], capture_output=True, text=True, check=True).stdout
    assert "watch" in out and "bench" in out


def test_inspect_writes_json_and_frames(session, clip, tmp_path, capsys):
    out = tmp_path / "events.json"
    frames = tmp_path / "frames"
    assert main(["inspect", str(clip), "--burst", "3", "--out", str(out), "--save-frames", str(frames)]) == 0
    data = json.loads(out.read_text())
    assert data["preset"] == "balanced" and data["burst"] == 3
    assert data["events"] and data["stats"]["frames"] == 240
    assert len(list(frames.glob("*.jpg"))) == 3 * len(data["events"])
    assert "triggers" in capsys.readouterr().out


def test_inspect_threshold_and_heartbeat_overrides(session, clip, tmp_path):
    out = tmp_path / "e.json"
    main(["inspect", str(clip), "--threshold", "0.99", "--max-idle-sec", "2", "--out", str(out)])
    reasons = {e["reason"] for e in json.loads(out.read_text())["events"]}
    assert reasons == {"heartbeat"}


def test_bench(session, clip, capsys):
    assert main(["bench", str(clip)]) == 0
    out = capsys.readouterr().out
    assert "ms/frame" in out and "vs 1 FPS" in out and "8 frames" in out


@pytest.mark.parametrize("flags", [["--burst", "3"], ["--dense"]])
def test_sheet(clip, tmp_path, capsys, flags):
    from PIL import Image

    path = tmp_path / "sheet.png"
    assert main(["sheet", str(clip), str(path), "--max-frames", "2", *flags]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["truncated"] and info["columns"] == 2
    with Image.open(path) as sheet:
        assert sheet.format == "PNG"
        sheet.verify()
