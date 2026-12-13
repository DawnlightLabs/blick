"""Pack selected events or a short clip into one chronological image."""

from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from blick.codec import CodecSignalExtractor
from blick.stream import BlickEvent


class ContactSheet:
    """Keep the first 1–30 tiles, with timestamps relative to the source start."""

    def __init__(self, max_frames: int = 30):
        if not 1 <= max_frames <= 30:
            raise ValueError("max_frames must be 1..30 for a contact sheet")
        self.max_frames = max_frames
        self._tiles: list[tuple[float, Image.Image]] = []
        self.truncated = False

    def _add(self, time: float, image: Image.Image) -> None:
        image.thumbnail((640, 480), Image.Resampling.LANCZOS)
        self._tiles.append((time, image))
        self._tiles.sort(key=lambda pair: pair[0])
        if len(self._tiles) > self.max_frames:
            self.truncated = True
            self._tiles.pop()

    def add_event(self, event: BlickEvent) -> None:
        """Append the selected ROI and any available follow-ups."""
        if event.image is None:
            raise ValueError("Contact sheets require decode_rgb=True")
        times = [event.timestamp_sec, *event.burst_timestamps]
        for t, frame in zip(times, [event.image, *event.burst_frames], strict=True):
            if len(self._tiles) == self.max_frames and t >= self._tiles[-1][0]:
                self.truncated = True
                break
            self._add(t, Image.fromarray(frame))

    @classmethod
    def from_clip(cls, path: str | Path, max_frames: int = 30) -> ContactSheet:
        """Dense reference for short clips. Bypasses the model and ROI selection."""
        sheet = cls(max_frames)
        with closing(CodecSignalExtractor().iter_video(path, keep_frames=True)) as frames:
            for i, sig in enumerate(frames):
                if i == max_frames:
                    sheet.truncated = True
                    break
                if i == 0:
                    start = sig.pts_sec
                sheet._add(sig.pts_sec - start, sig.av_frame.to_image())
        return sheet

    @property
    def columns(self) -> int:
        n = len(self._tiles)
        return n if n <= 3 else math.ceil(math.sqrt(n * 0.8))

    def metadata(self) -> dict:
        return {"columns": self.columns, "order": "row-major",
                "timestamps_sec": [round(t, 3) for t, _ in self._tiles],
                "truncated": self.truncated}

    def render(self) -> Image.Image | None:
        """Return a single RGB image or None if no frames were selected."""
        if not self._tiles:
            return None
        cols = self.columns
        rows = math.ceil(len(self._tiles) / cols)
        width = min(640, 1280 // cols)
        height = min(480, 1280 // rows - 22,
                     max(round(width * im.height / im.width) for _, im in self._tiles))
        height = max(1, height)
        canvas = Image.new("RGB", (cols * width, rows * (height + 22)), "#101114")
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=14)
        except TypeError:  # Pillow 10.0
            font = ImageFont.load_default()
        for i, (t, tile) in enumerate(self._tiles):
            x, y = i % cols * width, i // cols * (height + 22)
            im = tile.copy()
            im.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(im, (x + (width - im.width) // 2, y + (height - im.height) // 2))
            draw.text((x + 6, y + height + 3), f"{t:.3f} s", fill="white", font=font)
        return canvas
