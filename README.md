<p align="center">
  <b>Human Peripheral Vision for AI</b><br>
  Codec-native temporal gating and spatial ROI attention for streaming Video-LLMs and screen agents.<br>
  By <a href="https://dawnlightlabs.com">Dawnlight Labs</a> · Apache-2.0
</p>

<p align="center">
  <a href="https://huggingface.co/DawnlightLabs/blick-nano">Weights (Hugging Face)</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#when-not-to-use-blick">When Not to Use Blick</a>
</p>

---

<!-- HERO_VIDEO_PLACEHOLDER: Replace with 3-panel hero comparison asset (1 FPS vs RGB-Diff vs Blick-Nano + FiLM ROI) before public launch -->
> **Demo Showcase (Coming Soon):** *[Placeholder — 3-panel hero video comparing `1 FPS` polling vs. `OpenCV RGB-Diff` vs. `Blick-Nano v1.0.1` codec-domain triggers + FiLM ROI crop]*

---

## Why Peripheral Vision?

Today's streaming Video-LLMs and computer-use agents have no peripheral vision. Most pipelines run a blind **1 FPS full-frame loop** — shipping redundant high-resolution screenshots to a heavy vision encoder even while the screen sits idle, burning prompt tokens and latency on unchanged pixels. Pixel-diff heuristics help, yet still force CPU decoding of every single frame just to subtract consecutive RGB arrays.

**Blick** sits ahead of the VLM like human peripheral vision:

1. **Zero full-frame pixel work on CPU (`~0.81 ms/frame`).** Blick reads H.264 macroblock motion vectors (`AV_FRAME_DATA_MOTION_VECTORS`) and 8 lightweight bitstream telemetry features directly from compressed packets (`spatial_t: [1, 6, 22, 40]`, `tele_t: [1, 8]`).
2. **Event-driven foveal saccades (`p_trigger`) + anchor heartbeat.** A custom 2.18M-parameter CoordConv CNN + 2-layer causal GRU (`hidden=384`) fires only on genuine visual state changes or camera cuts, paired with an optional anchor heartbeat (e.g., every `6s`) so long-form VLM memory never goes stale.
3. **Where, not just when (`roi_mask`).** A FiLM-conditioned spatial head predicts a `22×40` ROI mask identifying the active region of the screen (a sliding dialog, terminal output, or UI pill) so variable-tile VLMs can inspect the foveated crop instead of the entire desktop.

<a id="benchmarks"></a>

## Benchmarks (`Blick-Nano v1.0.1`)

All evaluations below use the `2.35 MB` INT8 ONNX model (`blick_nano_v1.0.1_int8.onnx`) on CPU zero-shot — none of the evaluation videos appear in training. Raw JSON/CSV outputs and charts live in [`benchmarks/results/`](./benchmarks/results/).

### 1. Official Video-MME (35 Videos, 105 Official MCQs, Pure Visual)

Evaluated with `gemini-3.5-flash-lite` (`thinking_level="MINIMAL"`, subtitles disabled) on 35 `short` H.264 clips (`<= 240s`). Blick adds a `6s` anchor heartbeat (`max_idle_sec=6.0`).

| Condition | Frames Sent | Prompt Tokens | Token Reduction | MCQ Accuracy | Retention vs `1 FPS` | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1 FPS Baseline` | `2,918` | `3,244,897` | `0.0%` | `75.2%` (`79/105`) | `100.0%` | `24.46s` |
| `Blick Balanced (0.45) + 6s HB` | `1,692` | `1,885,596` | **`-41.9%`** | **`78.1%`** (`82/105`) | **`103.8%`** | **`13.86s`** |
| `Blick High-Recall (0.35) + 6s HB` | `2,278` | `2,535,056` | **`-21.9%`** | **`80.0%`** (`84/105`) | **`106.3%`** | `23.37s` |

<p align="center">
  <img src="./benchmarks/results/videomme_pareto.png" alt="Video-MME Accuracy vs Prompt Tokens Pareto Plot" width="88%">
</p>

### 2. Kinetics-GEBD Validation (`N=51` Clips, Human-Annotated Boundaries, No Heartbeat)

Zero-shot human-annotated event boundary detection (`kfkas/streaming-gebd-causal`, `13,499` frames, `265` primary boundaries):

| Method | `F1@Rel.Dis=0.05` | P / R (`@0.05`) | `±0.5s` F1 | Median Latency | CPU Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Blick v1.0.1 INT8 (0.45)` | **`0.546`** | `0.482 / 0.629` | `0.442` | `140 ms` | **`0.91 ms/frame`** |
| `Blick v1.0.1 INT8 (0.35)` | `0.525` | `0.415 / 0.716` | `0.443` | `120 ms` | **`0.91 ms/frame`** |
| `OpenCV RGB-Diff` | `0.537` | `0.373 / 0.956` | `0.463` | `111 ms` | `2.80 ms/frame` (`3.08x` slower) |
| `1 FPS Baseline` | `0.721` | `0.583 / 0.944` | `0.647` | `248 ms` | `—` |

### 3. 11-Video Zero-Shot Audit (`637` RGB Reference Events)

Zero-shot stream audit across 11 unseen MP4s spanning Hollywood films, F1 onboard footage, desktop IDE recordings, and 60 FPS animation:

| Method | Event P / R / F1 | Median Latency | Idle FP | Static I-FP | ROI Token Savings | Mean CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Blick v1.0.1 INT8 (0.45)` | **`0.512 / 0.626 / 0.564`** | `80 ms` | `83` | `14 / 327` (`0` Hawkeye `92.5s+`) | **`+86.8%`** | **`1.09 ms/frame`** |
| `1 FPS` | `0.308 / 0.854 / 0.453` | `208 ms` | `—` | `—` | `0.0%` | `—` |
| `OpenCV RGB-Diff` | `0.319 / 0.959 / 0.478` | `62 ms` | `—` | `—` | `-8.7%` | `—` |

### 4. End-to-End 4-Video VLM Eval (20 Objective QA, `gemini-3.5-flash-lite`)

Measured across `05_dynamic_island_ui.mp4`, `11_pc_recording.mp4`, `10_hawkeye_opening_credits.mp4`, and `03_skyfall.mp4` (`no heartbeat`):

| Condition | Frames Sent | Prompt Tokens | Token Reduction | QA Accuracy | Total VLM Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1 FPS` | `461` | `511,635` | `0.0%` | `80.0%` (`16/20`) | `57.55s` |
| `Blick Full-Frame` | `170` | `189,198` | `-63.0%` | `55.0%` (`11/20`) | `81.46s` |
| `Blick + ROI Crop` | `170` (`91` cropped) | `188,427` | **`-63.2%`** | `55.0%` (`11/20`) | **`27.67s`** (`2.08x` faster) |

> *Billing caveat:* Gemini charges a flat token rate per image under default `media_resolution`, so ROI cropping slashes Gemini latency `2.08x` while token savings come mainly from frame gating (`-63.2%`). Dynamic-tile VLMs (Claude, GPT-4o / OpenAI vision, Qwen-VL) additionally charge fewer visual tokens for smaller ROI crops (corresponding to `+86.8%` theoretical ROI savings in our 11-video audit). As shown in Video-MME above, pairing event triggers with a `6s` anchor heartbeat avoids missed static context on multi-part QA.

---

<a id="quickstart"></a>

## Quickstart

```bash
pip install blick
# Optional MCP server support:
pip install "blick[mcp]"
```

On first use, Blick automatically downloads `blick_nano_v1.0.1_int8.onnx` (`2.35 MB`) from [`DawnlightLabs/blick-nano`](https://huggingface.co/DawnlightLabs/blick-nano) into your local Hugging Face cache.

```python
from blick import BlickStream, StreamConfig

stream = BlickStream(
    StreamConfig(
        mode="balanced",      # "high_recall" (0.35), "balanced" (0.45), or "ultra_saver" (0.60)
        cooldown_sec=0.5,
        max_idle_sec=6.0,     # anchor heartbeat keeps static VLM context fresh
    )
)

for event in stream.iter_events("recording.mp4"):
    # Forward event.image (full frame or padded FiLM ROI crop) + event.timestamp_sec to your VLM
    print(f"[{event.timestamp_sec:.2f}s] reason={event.reason} p={event.p_trigger:.2f} roi={event.roi_box_px}")
```

CLI and MCP entrypoints:

```bash
blick scan recording.mp4 --mode balanced --json
blick-mcp
```

---

<a id="when-not-to-use-blick"></a>

## When Not to Use Blick

Blick is built for inter-predicted H.264 video streams (`P`/`B`-frames carrying macroblock motion vectors). Do **not** expect good results when:

- **Your input has no motion vectors:** RAW image sequences, MJPEG streams, PNG screencasts, or all-intra (`I-frame-only`) encodes force Blick to fall back on packet-size heuristics alone.
- **Events have near-zero visual motion *and* require sub-second latency:** A silent 1-pixel status dot flip or subtle pure-luminance color change on a static screen may wait until the next `max_idle_sec` anchor heartbeat unless bitrate spikes sharply.
- **You rely on audio or subtitles:** Blick analyzes the compressed video stream only (`pure visual`); speech cues and caption events need ASR or subtitle parsing.
- **You only process tiny `<2s` clips infrequently:** Running FFmpeg + ONNX isn't bottlenecked there anyway, so sampling uniform frames may be simpler.

---

## Repository Layout

```text
blick/
├── pyproject.toml
├── LICENSE                      # Apache-2.0 (Dawnlight Labs)
├── src/blick/
│   ├── __init__.py
│   ├── codec.py                 # Causal PyAV H.264 motion-vector & telemetry extractor
│   ├── model.py                 # CPU ONNX Runtime streaming session & HF downloader
│   ├── stream.py                # Trigger cooldown, noise gate, heartbeat & ROI cropping
│   ├── cli.py                   # `blick` CLI
│   └── mcp_server.py            # `blick-mcp` MCP server
└── benchmarks/results/          # Locked JSON, CSV, and PNG benchmark artifacts
```

## License

Apache-2.0 — see [LICENSE](./LICENSE). Model checkpoints are hosted on Hugging Face at [`DawnlightLabs/blick-nano`](https://huggingface.co/DawnlightLabs/blick-nano).
