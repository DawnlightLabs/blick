"""04 · Many cameras on one CPU: RGB frame-diff watcher vs Blick, N concurrent H.264 streams.

"Without Blick" is the usual cheap motion watcher: decode, convert every frame to RGB, and
diff it against the previous one (OpenCV). "With Blick": decode with motion-vector export,
build the codec features and run the INT8 ONNX model, with no RGB conversion.
Each stream runs in its own process with one ONNX/OpenCV thread.

    python 04_edge_multistream.py clip1.mp4 clip2.mp4 ...   [--seconds 15] [--streams 1,2,4,8]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import platform
import subprocess
import time
from pathlib import Path

DEFAULT_CLIPS = sorted(str(p) for p in Path("../../../test-videos").glob("*.mp4")
                       if p.name[:2] in {"01", "02", "03", "04", "05", "06", "10", "11"})


def run_rgb_diff(path: str, seconds: float) -> int:
    import av
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    c = av.open(path)
    s = c.streams.video[0]
    prev, n, t0 = None, 0, None
    for f in c.decode(s):
        t0 = f.time if t0 is None else t0
        if f.time - t0 > seconds:
            break
        rgb = f.to_ndarray(format="rgb24")
        if prev is not None:
            float(np.mean(cv2.absdiff(rgb, prev)))  # the motion score a watcher would threshold
        prev = rgb
        n += 1
    c.close()
    return n


def run_blick(path: str, seconds: float) -> int:
    import blick

    w = blick.BlickWatcher(path, "balanced", decode_rgb=False, cap_seconds=seconds)
    for _ in w:
        pass
    return int(w.stats["frames"])


def _worker(args: tuple[str, str, float]) -> tuple[int, float]:
    kind, path, seconds = args
    t0 = time.perf_counter()
    n = (run_blick if kind == "blick" else run_rgb_diff)(path, seconds)
    return n, time.perf_counter() - t0


def measure(kind: str, clips: list[str], n_streams: int, seconds: float) -> tuple[float, float]:
    jobs = [(kind, clips[i % len(clips)], seconds) for i in range(n_streams)]
    t0 = time.perf_counter()
    with mp.Pool(n_streams) as pool:
        res = pool.map(_worker, jobs)
    wall = time.perf_counter() - t0
    frames = sum(n for n, _ in res)
    ms_per_frame = 1000 * sum(w for _, w in res) / frames  # per-stream CPU time per frame
    return frames / wall, ms_per_frame


def cpu_name() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=10, check=False).stdout.strip()
        return out or platform.processor()
    except (OSError, subprocess.SubprocessError):
        return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", default=DEFAULT_CLIPS)
    ap.add_argument("--seconds", type=float, default=15.0, help="Seconds of each clip per stream.")
    ap.add_argument("--streams", default="1,2,4,8")
    a = ap.parse_args()
    counts = [int(x) for x in a.streams.split(",")]
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    # Warm both pipelines once (model load, file cache) so the first row isn't penalised.
    _worker(("blick", a.clips[0], 1.0))
    _worker(("rgb", a.clips[0], 1.0))

    print(f"\n{cpu_name()} | {os.cpu_count()} logical CPUs | {len(a.clips)} clips | {a.seconds:.0f}s each\n")
    print(f"{'streams':>7} | {'RGB diff: total FPS':>19} {'ms/frame':>9} {'30fps cams':>10} | "
          f"{'Blick: total FPS':>16} {'ms/frame':>9} {'30fps cams':>10}")
    print("-" * 92)
    for n in counts:
        f_r, ms_r = measure("rgb", a.clips, n, a.seconds)
        f_b, ms_b = measure("blick", a.clips, n, a.seconds)
        print(f"{n:>7} | {f_r:>19.0f} {ms_r:>9.2f} {f_r / 30:>10.1f} | {f_b:>16.0f} {ms_b:>9.2f} {f_b / 30:>10.1f}")
    print("\n'30fps cams' = total FPS / 30: how many real-time 30 FPS streams that throughput could cover.")
    print("RGB diff only scores motion; Blick also returns a trigger decision and an ROI box.")


if __name__ == "__main__":
    main()
