"""Command-line interface for running Blick on videos and streams."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `blick` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="blick",
        description="Codec-native peripheral vision gating for video streams and VLMs.",
    )
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser("scan", help="Scan a video and emit trigger timestamps + ROI boxes.")
    scan.add_argument("source", help="Path or stream URL (H.264/MP4/RTSP).")
    scan.add_argument("--mode", choices=["high_recall", "balanced", "ultra_saver"], default="balanced")
    scan.add_argument("--max-idle-sec", type=float, default=6.0)
    scan.add_argument("--json", action="store_true", help="Emit JSON lines.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint registered as `blick`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    raise NotImplementedError(f"CLI command '{args.command}' is not implemented yet.")


if __name__ == "__main__":
    raise SystemExit(main())
