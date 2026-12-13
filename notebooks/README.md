# Blick Experiment & Benchmark Notebooks (`01`–`10`)

Reproducible Google Colab notebooks documenting the full progression of **Blick-Nano** from initial H.264 motion-vector prototyping through distillation, calibration, public benchmarks, and hero demo rendering.

> **Note:** Inline PNG/JPEG outputs and transient Colab widget blobs have been stripped to keep repository sizes small; all text tables and execution metrics remain intact, and saved plots/CSVs/JSONs live under [`../benchmarks/results/`](../benchmarks/results/). Note that `01_codec_extractor.ipynb` and `02_blick_nano_train.ipynb` were archived from `Colab Notebooks/` while `03`–`10` live under `Colab Notebooks/Blick/`.

| # | Notebook | What It Reproduces |
| :---: | :--- | :--- |
| `01` | [`01_codec_extractor.ipynb`](./01_codec_extractor.ipynb) | Prototype PyAV H.264 compressed-domain extractor (motion vectors + packet bitrate spikes), statistical spike detector, and initial trace export (`watcher_trace_v1.npz`). |
| `02` | [`02_blick_nano_train.ipynb`](./02_blick_nano_train.ipynb) | Synthetic H.264 dataset generation (`blick_synth_v1.npz`), initial `Blick-Nano v0.1` (`Conv+GRU`) training, and streaming ONNX export (`blick_nano_v0.1.onnx`). |
| `03` | [`03_blick_real_stress_test.ipynb`](./03_blick_real_stress_test.ipynb) | Zero-shot CPU stress test of `blick_nano_v0.1.onnx` across 11 unseen MP4s vs. `1 FPS` and `OpenCV RGB-Diff`, cataloging I-frame, B-frame, global-motion, and idle ringing failures. |
| `04` | [`04_blick_nano_v02_train.ipynb`](./04_blick_nano_v02_train.ipynb) | Upgraded `extract_codec_signals_v2` (B-frame L0/L1 alignment, FPS scaling, global-motion subtraction, causal EMAs), multi-scenario synthetic clips (`blick_synth_v2.npz`), and `Blick-Nano v0.2` FiLM mask training. |
| `05` | [`05_blick_v02_audit.ipynb`](./05_blick_v02_audit.ipynb) | Quantitative Precision/Recall/Latency & Static I-Frame FP audit of `blick_nano_v0.2.onnx` against an objective RGB reference teacher plus zero-retrain EMA-floor (`>= 6.5`) and low-BPP gate ablation. |
| `06` | [`06_blick_nano_v10_distill.ipynb`](./06_blick_nano_v10_distill.ipynb) | Offline RGB teacher–student distillation over real H.264 clips + synthetic UI negatives (`extract_codec_signals_v3`), training `Blick-Nano v1.0`, val calibration sweep, and FP32/INT8 ONNX export + 11-video audit. |
| `07` | [`07_blick_nano_v101_screen_patch.ipynb`](./07_blick_nano_v101_screen_patch.ipynb) | Warm-start fine-tuning of final `Blick-Nano v1.0.1` with 60 desktop/IDE clips and `3.5x` static periodic I-frame penalty, FP32/INT8 ONNX export, and final 11-video zero-shot audit. |
| `08` | [`08_blick_vlm_eval.ipynb`](./08_blick_vlm_eval.ipynb) | End-to-end 4-video Gemini VLM visual QA benchmark (20 objective questions) comparing `1 FPS`, `Blick Full-Frame`, and `Blick + ROI Crop` prompt tokens, accuracy, and response latency. |
| `09` | [`09_blick_public_benchmarks.ipynb`](./09_blick_public_benchmarks.ipynb) | Public zero-shot benchmarks of `blick_nano_v1.0.1_int8.onnx` on official **Video-MME** (35 videos, 105 MCQs with `6s` anchor heartbeat) and human-annotated **Kinetics-GEBD Val** (`N=51`). |
| `10` | [`10_blick_hero_demos.ipynb`](./10_blick_hero_demos.ipynb) | Renders synchronized `1920x1080` (30 fps) 3-panel hero comparison videos (`libx264` `.mp4`, `libvpx-vp9` `.webm`, and `*_poster.png`) using the `v1.0.1 INT8` pipeline. |
