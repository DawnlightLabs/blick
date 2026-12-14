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

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25155961"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25155961.svg" alt="DOI 10.5281/zenodo.25155961"></a>
</p>

---

[Docs and agent setup](https://blick.dawnlightlabs.com/docs) · [Agent index](https://blick.dawnlightlabs.com/llms.txt) · [Markdown reference](https://blick.dawnlightlabs.com/docs.md)

Connect to `https://mcp.blick.dawnlightlabs.com/mcp` over Streamable HTTP and call `inspect_video` with no arguments for the free payment sample. Other clips require a bearer key. Use [local MCP](https://blick.dawnlightlabs.com/docs#local) for private files and screen access.

[Research](https://blick.dawnlightlabs.com/research) compares source video, 1 FPS sampling and Blick side by side.
[Applications](https://blick.dawnlightlabs.com/applications) shows UI animation, desktop-agent and live-video use cases.

---

## Why Peripheral Vision?

Today's streaming Video-LLMs and computer-use agents have no peripheral vision. Most pipelines run a blind **1 FPS full-frame loop** — shipping redundant high-resolution screenshots to a heavy vision encoder even while the screen sits idle, burning prompt tokens and latency on unchanged pixels. Pixel-diff heuristics help, yet still convert every frame to RGB and subtract consecutive arrays on the CPU.

**Blick** sits ahead of the VLM like human peripheral vision:

1. **No RGB conversion or pixel analysis.** Blick reads the H.264 macroblock motion vectors the decoder exports (`AV_FRAME_DATA_MOTION_VECTORS`) plus 8 lightweight bitstream telemetry features (`spatial_t: [1, 6, 22, 40]`, `tele_t: [1, 8]`). PyAV still decodes each frame to YUV to export the vectors; RGB conversion happens only for the frames Blick selects. Model inference takes `0.81 ms/frame` on CPU; the full PyAV + ONNX pipeline runs at `~520 FPS` on 720p (`~1.9 ms/frame`, measured locally).
2. **Event-driven foveal saccades (`p_trigger`) + anchor heartbeat.** A custom 2.18M-parameter CoordConv CNN + 2-layer causal GRU (`hidden=384`) fires only on genuine visual state changes or camera cuts, paired with an optional anchor heartbeat (e.g., every `6s`) so long-form VLM memory never goes stale.
3. **Where, not just when (`roi_mask`).** A FiLM-conditioned spatial head predicts a `22×40` ROI mask identifying the active region of the screen (a sliding dialog, terminal output, or UI pill) so variable-tile VLMs can inspect the foveated crop instead of the entire desktop.

<a id="benchmarks"></a>

## Benchmarks (`Blick-Nano 1`)

All evaluations below use the `2.35 MB` INT8 ONNX model (`blick_nano_v1.0.1_int8.onnx`) on CPU zero-shot — none of the evaluation videos appear in training. Raw JSON/CSV outputs and charts live in [`benchmarks/results/`](https://github.com/DawnlightLabs/blick/tree/main/benchmarks/results).

### 1. Official Video-MME (35 Videos, 105 Official MCQs, Pure Visual)

Evaluated with `gemini-3.5-flash-lite` (`thinking_level="MINIMAL"`, subtitles disabled) on 35 `short` H.264 clips (`<= 240s`). Blick adds a `6s` anchor heartbeat (`max_idle_sec=6.0`).

| Condition | Frames Sent | Prompt Tokens | Token Reduction | MCQ Accuracy | Retention vs `1 FPS` | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1 FPS Baseline` | `2,918` | `3,244,897` | `0.0%` | `75.2%` (`79/105`) | `100.0%` | `24.46s` |
| `Blick Balanced (0.45) + 6s HB` | `1,692` | `1,885,596` | **`-41.9%`** | **`78.1%`** (`82/105`) | **`103.8%`** | **`13.86s`** |
| `Blick High-Recall (0.35) + 6s HB` | `2,278` | `2,535,056` | **`-21.9%`** | **`80.0%`** (`84/105`) | **`106.3%`** | `23.37s` |

<p align="center">
  <img src="https://raw.githubusercontent.com/DawnlightLabs/blick/main/benchmarks/results/videomme_pareto.png" alt="Video-MME Accuracy vs Prompt Tokens Pareto Plot" width="88%">
</p>

### 2. Kinetics-GEBD Validation (`N=51` Clips, Human-Annotated Boundaries, No Heartbeat)

Zero-shot human-annotated event boundary detection (`kfkas/streaming-gebd-causal`, `13,499` frames, `265` primary boundaries):

| Method | `F1@Rel.Dis=0.05` | P / R (`@0.05`) | `±0.5s` F1 | Median Latency | CPU Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Blick-Nano 1 INT8 (0.45)` | **`0.546`** | `0.482 / 0.629` | `0.442` | `140 ms` | **`0.91 ms/frame`** |
| `Blick-Nano 1 INT8 (0.35)` | `0.525` | `0.415 / 0.716` | `0.443` | `120 ms` | **`0.91 ms/frame`** |
| `OpenCV RGB-Diff` | `0.537` | `0.373 / 0.956` | `0.463` | `111 ms` | `2.80 ms/frame` (`3.08x` slower) |
| `1 FPS Baseline` | `0.721` | `0.583 / 0.944` | `0.647` | `248 ms` | `—` |

### 3. 11-Video Zero-Shot Audit (`637` RGB Reference Events)

Zero-shot stream audit across 11 unseen MP4s spanning Hollywood films, F1 onboard footage, desktop IDE recordings, and 60 FPS animation:

| Method | Event P / R / F1 | Median Latency | Idle FP | Static I-FP | ROI Token Savings | Mean CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Blick-Nano 1 INT8 (0.45)` | **`0.512 / 0.626 / 0.564`** | `80 ms` | `83` | `14 / 327` (`0` Hawkeye `92.5s+`) | **`+86.8%`** | **`1.09 ms/frame`** |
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
pip install blick-sdk          # imports as `blick`, adds the `blick` and `blick-mcp` commands
# Optional MCP server support:
pip install "blick-sdk[mcp]"
```

On first use, Blick automatically downloads `blick_nano_v1.0.1_int8.onnx` (`2.35 MB`) from [`DawnlightLabs/blick-nano`](https://huggingface.co/DawnlightLabs/blick-nano) into your local Hugging Face cache.
Blick SDK `v1.0.0` ships the Blick-Nano 1 model; its checkpoint files keep their original
`v1.0.1` build tag in the filename.

```python
import blick

# Presets: "balanced" (0.45, default), "high_recall" (0.35), "ultra_saver" (0.60)
for event in blick.watch("recording.mp4", preset="balanced", burst=1):
    # event.image is the padded FiLM ROI crop (or the full frame when the change is large)
    print(f"[{event.timestamp_sec:.2f}s] {event.reason} score={event.score:.2f} box={event.roi_box}")
```

`source` can be a file, an `rtsp://` URL, or `"screen"` (desktop capture through ffmpeg:
`gdigrab` on Windows, `avfoundation` on macOS, `x11grab` on Linux). Each `BlickEvent` carries
`timestamp_sec`, `frame_index`, `score`, `reason` (`"trigger"` or `"heartbeat"`), `roi_box`,
`frame_rgb`, `roi_crop` and `burst_frames`. With `burst=3`, a trigger also returns follow-up
crops at `+100 ms` and `+250 ms` for sub-second UI animations.

| Preset | Threshold | Cooldown | Heartbeat (`max_idle_sec`) |
|---|---|---|---|
| `balanced` *(default)* | `0.45` | `0.5 s` | `6 s` |
| `high_recall` | `0.35` | `0.5 s` | `6 s` |
| `ultra_saver` | `0.60` | `0.75 s` | `10 s` |

Non-H.264 input raises `blick.UnsupportedCodecError`; convert it with
`blick.transcode_to_h264(src, dst)` or `ffmpeg -i in.mov -c:v libx264 out.mp4`.

### CLI

```bash
blick inspect recording.mp4 --preset balanced --burst 1 --out events.json   # add --save-frames DIR for JPEGs
blick watch --source screen --preset balanced                               # or an rtsp:// URL / a file
blick bench recording.mp4                                                   # CPU ms/frame + frames vs 1 FPS
```

### MCP server (Claude Code, Cursor, Codex)

```bash
claude mcp add blick -- blick-mcp
```

Tools: `inspect_video(path, preset="balanced", burst=1, max_frames=30)`,
`wait_for_visual_change(source="screen", timeout_sec=30, preset="balanced", burst=1)`,
`get_recent_keyframes(limit=5)`. Results are a JSON summary plus JPEG images.

`blick-mcp` runs in two modes:

- **Local (`stdio`, default)** for coding tools on your machine: local files, `rtsp://`
  streams and the live screen. This is what `claude mcp add blick -- blick-mcp` starts.
- **Remote (`streamable-http`)** for web chat apps that connect to a URL:

  ```bash
  blick-mcp --transport streamable-http --host 0.0.0.0 --port 8000   # also reads $PORT
  # or: docker build -t blick-mcp . && docker run -p 8000:8000 blick-mcp
  ```

  Point the app at `http://<host>:8000/mcp`. Remote mode only reads public `http(s)://`
  H.264 video URLs (50 MB max, 30 s download timeout, private and local addresses
  refused, temp file deleted after each call). The screen, local paths and
  `get_recent_keyframes` are local-only. Put it behind HTTPS and your own auth before
  exposing it publicly.

### Contact sheets

Use MCP `inspect_video(path, burst=3, output="sheet")` to return one timestamped JPEG
of the first 30 selected images, including burst follow-ups. For a live event use
`wait_for_visual_change(burst=3, output="sheet")`. Both default to separate images.
The JSON field `sheet.timestamps_sec` follows reading order across each row.
Check `sheet.truncated` before assuming the sheet covers the recording. An empty
selection returns no image.

For a short H.264 animation, `inspect_video(path, output="dense_sheet")` takes
the first 30 consecutive full frames, bypassing the model, crops and recent history.
At 30 fps that covers one second. Set `max_frames` from 1 to 30 for either sheet mode.
Each sheet fits within 1280 x 1280 pixels. Use separate images for fine text.

```bash
blick sheet recording.mp4 selected.jpg --burst 3
blick sheet animation.mp4 dense.jpg --dense
```

```python
import blick

sheet = blick.ContactSheet(max_frames=30)
for event in blick.watch("recording.mp4", burst=3):
    sheet.add_event(event)
    if sheet.truncated:
        break
image = sheet.render()  # PIL image, or None when there are no events
if image is not None:
    image.save("selected.png")

dense = blick.ContactSheet.from_clip("animation.mp4")
print(dense.metadata())
```

---

<a id="when-not-to-use-blick"></a>

## When Not to Use Blick

Blick is built for inter-predicted H.264 video streams (`P`/`B`-frames carrying macroblock motion vectors). Do **not** expect good results when:

- **Your input has no motion vectors:** RAW image sequences, MJPEG streams, PNG screencasts, or all-intra (`I-frame-only`) encodes force Blick to fall back on packet-size heuristics alone.
- **You need to know when new text appears in a terminal:** new lines are intra-coded with no motion vectors, and large scrolls can be encoded as keyframes. In our rendered-terminal test Blick noticed `0/5` build-output events (see [`examples/before_after`](https://github.com/DawnlightLabs/blick/tree/main/examples/before_after)).
- **A flat element pops in instantly on an otherwise perfectly static screen:** with no motion vectors, a synthetic instant toast on a frozen frame scored only `~0.1` in our tests (a real Windows notification on a live desktop was caught at appearance). Brief flashes can trigger on their *disappearance*, so the selected frame may no longer show them.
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
├── examples/before_after/       # Measured Without-vs-With Blick comparisons
├── tests/                       # pytest suite + golden reference-parity fixture
├── notebooks/                   # Research notebooks (training, audits, benchmarks)
└── benchmarks/results/          # Locked JSON, CSV, and PNG benchmark artifacts
```

## License

Apache-2.0 — see [LICENSE](https://github.com/DawnlightLabs/blick/blob/main/LICENSE). Model checkpoints are hosted on Hugging Face at [`DawnlightLabs/blick-nano`](https://huggingface.co/DawnlightLabs/blick-nano).
