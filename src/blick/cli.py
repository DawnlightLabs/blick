"""`blick` command-line interface: inspect, sheet, watch, bench."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from blick.sheet import ContactSheet
from blick.stream import PRESETS, BlickWatcher


def _add_policy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    p.add_argument("--threshold", type=float, default=None, help="Override the preset threshold.")
    p.add_argument("--max-idle-sec", type=float, default=None,
                   help="Override the heartbeat interval (0 disables heartbeats).")
    p.add_argument("--burst", type=int, choices=[1, 2, 3], default=1,
                   help="Frames per trigger: 1, or 3 for trigger + 100 ms + 250 ms.")
    p.add_argument("--no-crop", action="store_true", help="Send full frames instead of ROI crops.")
    p.add_argument("--model", default=None, help="Path to a Blick-Nano ONNX file.")


def _watcher(args: argparse.Namespace, source: str, **kw) -> BlickWatcher:
    extra = {}
    if args.max_idle_sec is not None:
        extra["max_idle_sec"] = args.max_idle_sec or None
    return BlickWatcher(
        source,
        args.preset,
        threshold=args.threshold,
        burst=args.burst,
        crop_roi=not args.no_crop,
        model_path=args.model,
        **extra,
        **kw,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blick",
        description="Peripheral vision for AI: pick the H.264 frames worth sending to a VLM.",
    )
    sub = parser.add_subparsers(dest="command")

    ins = sub.add_parser("inspect", help="Run Blick over a video and list the selected frames.")
    ins.add_argument("video", help="H.264 video file or stream URL.")
    _add_policy_args(ins)
    ins.add_argument("--out", type=Path, default=None, help="Write events as JSON here.")
    ins.add_argument("--save-frames", type=Path, default=None,
                     help="Directory to save each event's image (and burst frames) as JPEG.")

    sheet = sub.add_parser("sheet", help="Pack selected frames into a timestamped contact sheet.")
    sheet.add_argument("video", help="H.264 video file.")
    sheet.add_argument("out", type=Path, help="Output image (.jpg or .png).")
    sheet.add_argument("--max-frames", type=int, default=30, help="Tile limit (1..30).")
    sheet.add_argument("--dense", action="store_true",
                       help="Use consecutive full frames from the start, bypass selection.")
    _add_policy_args(sheet)

    wat = sub.add_parser("watch", help="Watch a live source and print events as JSON lines.")
    wat.add_argument("--source", default="screen",
                     help="'screen' (desktop capture via ffmpeg), an rtsp:// URL, or a file.")
    _add_policy_args(wat)
    wat.add_argument("--duration", type=float, default=None, help="Stop after N seconds.")

    ben = sub.add_parser("bench", help="Measure CPU speed and frame savings vs 1 FPS sampling.")
    ben.add_argument("video", help="H.264 video file.")
    ben.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    ben.add_argument("--model", default=None, help="Path to a Blick-Nano ONNX file.")
    return parser


def _save_jpeg(arr, path: Path) -> None:
    from PIL import Image

    Image.fromarray(arr).save(path, format="JPEG", quality=85)


def cmd_inspect(args: argparse.Namespace) -> int:
    w = _watcher(args, args.video, decode_rgb=args.save_frames is not None)
    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)
    events = []
    for ev in w:
        events.append(ev.to_dict())
        if args.save_frames:
            stem = f"{ev.frame_index:06d}_{ev.reason}"
            _save_jpeg(ev.image, args.save_frames / f"{stem}.jpg")
            for i, b in enumerate(ev.burst_frames, start=1):
                _save_jpeg(b, args.save_frames / f"{stem}_burst{i}.jpg")
        print(f"{ev.timestamp_sec:8.2f}s  {ev.reason:<9} score={ev.score:.3f}  "
              f"box={list(ev.roi_box)}{'  (crop)' if ev.cropped else ''}")
    s = w.stats
    print(f"\n{s['triggers']} triggers + {s['heartbeats']} heartbeats over {s['duration_sec']:.1f}s "
          f"({s['frames']} frames, {s['ms_per_frame']:.2f} ms/frame)")
    if args.out:
        payload = {"source": str(args.video), "preset": args.preset, "burst": args.burst,
                   "stats": s, "events": events}
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    if not 1 <= args.max_frames <= 30 or args.out.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        print("Expected --max-frames 1..30 and a JPEG or PNG output.", file=sys.stderr)
        return 2
    if args.dense:
        sheet = ContactSheet.from_clip(args.video, args.max_frames)
    else:
        sheet = ContactSheet(args.max_frames)
        for event in _watcher(args, args.video):
            sheet.add_event(event)
            if sheet.truncated:
                break
    canvas = sheet.render()
    if canvas is None:
        print("No frames selected. No sheet written.", file=sys.stderr)
        return 1
    canvas.save(args.out, quality=90)
    print(json.dumps(sheet.metadata()))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    w = _watcher(args, args.source, decode_rgb=False, max_wall_sec=args.duration)
    print(f"watching {args.source} (preset={args.preset}); Ctrl+C to stop", file=sys.stderr)
    try:
        for ev in w:
            print(json.dumps(ev.to_dict()), flush=True)
    except KeyboardInterrupt:
        pass
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    w = BlickWatcher(args.video, args.preset, decode_rgb=False, model_path=args.model)
    for _ in w:
        pass
    s = w.stats
    sent = s["triggers"] + s["heartbeats"]
    one_fps = max(1, math.ceil(s["duration_sec"]))
    print(f"video        {args.video}")
    print(f"frames       {s['frames']} over {s['duration_sec']:.1f}s")
    print(f"CPU speed    {s['ms_per_frame']:.2f} ms/frame  ({1000 / s['ms_per_frame']:.0f} FPS, "
          "PyAV decode + MV features + ONNX)")
    print(f"selected     {s['triggers']} triggers + {s['heartbeats']} heartbeats = {sent} frames "
          f"(preset {args.preset})")
    print(f"vs 1 FPS     {one_fps} frames -> {100 * (sent / one_fps - 1):+.1f}% frames "
          "(token change is proportional only for fixed per-image pricing)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {"sheet": cmd_sheet, "inspect": cmd_inspect, "watch": cmd_watch, "bench": cmd_bench}
    if args.command is None:
        parser.print_help()
        return 0
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
