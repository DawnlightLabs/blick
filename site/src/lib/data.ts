// Every number on the site lives here, with its source. Do not edit a number without
// re-measuring it: sources are benchmarks/results/*, examples/before_after/README.md,
// and local runs of the `blick` package (Intel Core Ultra 7 255H, CPU only, 13 Dec 2026).

export const LINKS = {
  doi: "https://doi.org/10.5281/zenodo.25155962",
  concept: "https://doi.org/10.5281/zenodo.25155961",
  github: "https://github.com/DawnlightLabs/blick",
  hf: "https://huggingface.co/DawnlightLabs/blick-nano",
  pypi: "https://pypi.org/project/blick-sdk/",
  dawnlight: "https://dawnlightlabs.com",
  dawnroom: "https://dawnroom.dawnlightlabs.com",
  examples: "https://github.com/DawnlightLabs/blick/tree/main/examples/before_after",
  results: "https://github.com/DawnlightLabs/blick/tree/main/benchmarks/results",
};

export const VERSION = "1";
export const SDK_VERSION = "v1.0.0";

// Locally measured: model-only from audit_v101_summary.json (onnx_benchmark.int8_ms / int8_fps);
// full pipeline from `blick bench` / parity runs on 720p clips (slice 1).
export const SPEED = {
  modelMs: "0.81 ms",
  modelFps: "1,241 FPS",
  pipelineMs: "~1.9 ms",
  pipelineFps: "~520 FPS",
};

// site/public/demos/hero_demos_manifest.json
export const DEMOS = [
  { id: "hero_dynamic_island", label: "Dynamic Island UI", dur: "20 s", frames: "12 frames, where 1 FPS sends 20", saving: "−40%", events: "11 triggers, 1 heartbeat" },
  { id: "hero_hawkeye_cut", label: "Cinema and credits", dur: "11.2 s", frames: "8 frames, where 1 FPS sends 12", saving: "−33.3%", events: "" },
] as const;

export type Row = { cells: string[]; blick?: boolean };

// benchmarks/results/videomme_summary.json
export const VIDEOMME = {
  head: ["Condition", "Frames", "Prompt tokens", "vs 1 FPS", "MCQ accuracy", "Retention", "Avg latency"],
  rows: [
    { cells: ["1 FPS baseline", "2,918", "3,244,897", "—", "75.2% (79/105)", "100.0%", "24.46 s"] },
    { cells: ["Blick balanced (0.45) + 6 s HB", "1,692", "1,885,596", "−41.9%", "78.1% (82/105)", "103.8%", "13.86 s"], blick: true },
    { cells: ["Blick high-recall (0.35) + 6 s HB", "2,278", "2,535,056", "−21.9%", "80.0% (84/105)", "106.3%", "23.37 s"], blick: true },
  ] as Row[],
  points: [
    { label: "1 FPS", tokensM: 3.245, acc: 75.2, blick: false },
    { label: "Blick balanced", tokensM: 1.886, acc: 78.1, blick: true },
    { label: "Blick high-recall", tokensM: 2.535, acc: 80.0, blick: true },
  ],
};

// benchmarks/results/boundary_bench_summary.csv
export const GEBD = {
  head: ["Method", "F1 @ Rel.Dis 0.05", "P / R", "F1 ±0.5 s", "Median latency", "CPU"],
  rows: [
    { cells: ["Blick INT8 (0.45)", "0.546", "0.482 / 0.629", "0.442", "140 ms", "0.91 ms/frame"], blick: true },
    { cells: ["Blick INT8 (0.35)", "0.525", "0.415 / 0.716", "0.443", "120 ms", "0.91 ms/frame"], blick: true },
    { cells: ["OpenCV RGB-diff", "0.537", "0.373 / 0.956", "0.463", "111 ms", "2.80 ms/frame"] },
    { cells: ["1 FPS baseline", "0.721", "0.583 / 0.944", "0.647", "248 ms", "—"] },
  ] as Row[],
};

// benchmarks/results/audit_v101_summary.json (aggregate)
export const AUDIT = {
  head: ["Method", "Event P / R / F1", "Median latency", "Est. area saved", "CPU"],
  rows: [
    { cells: ["Blick INT8 (0.45)", "0.512 / 0.626 / 0.564", "80 ms", "+86.8%", "1.09 ms/frame"], blick: true },
    { cells: ["1 FPS", "0.308 / 0.854 / 0.453", "208 ms", "0%", "—"] },
    { cells: ["OpenCV RGB-diff", "0.319 / 0.959 / 0.478", "62 ms", "−8.7%", "—"] },
  ] as Row[],
};

// benchmarks/results/vlm_eval_summary.json (aggregate, no heartbeat)
export const VLM4 = {
  head: ["Condition", "Frames", "Prompt tokens", "vs 1 FPS", "QA accuracy", "Total VLM latency"],
  rows: [
    { cells: ["1 FPS", "461", "511,635", "—", "80.0% (16/20)", "57.55 s"] },
    { cells: ["Blick full frame", "170", "189,198", "−63.0%", "55.0% (11/20)", "81.46 s"], blick: true },
    { cells: ["Blick + ROI crop", "170 (91 cropped)", "188,427", "−63.2%", "55.0% (11/20)", "27.67 s"], blick: true },
  ] as Row[],
};

// examples/before_after/README.md (slice 3 measurements)
export type Compare = {
  id: string;
  tab: string;
  scene: string;
  without: string;
  with: string;
  metrics: { label: string; usage?: boolean; without: string; with: string }[];
  limit: string;
};

export const COMPARE: Compare[] = [
  {
    id: "ui",
    tab: "Fast UI animations",
    scene: "105 s iPhone UI recording · 54 change windows · burst=3 + ROI crop",
    without: `# 1 FPS: one full frame every second
for t in range(int(duration)):
    frame = grab_frame("ui.mp4", t)
    vlm.send(frame)`,
    with: `import blick

for ev in blick.watch(
    "ui.mp4", preset="balanced",
    burst=3, crop_roi=True,
):
    # Crop the moving area on trigger,
    # then at +100 ms and +250 ms.
    vlm.send(
        ev.image, *ev.burst_frames
    )`,
    metrics: [
      { label: "Changes ≥ 0.5 s with 3+ frames", without: "3 / 13", with: "10 / 13" },
      { label: "Estimated LLM usage", usage: true, without: "126,776", with: "91,761 (−27.6%)" },
      { label: "Images sent", without: "106", with: "147" },
    ],
    limit: "Animations under 0.5 s: Blick sees 8/19 (1 FPS 6/19) but gets 3+ frames for only 2/19 — it often fires mid-animation.",
  },
  {
    id: "qa",
    tab: "UI notification QA",
    scene: "40 s real Windows desktop · 3 notifications, 3 one-second modals",
    without: `# Screenshot every second, send the full frame
while recording:
    shot = screenshot()
    qa_agent.check(shot)
    time.sleep(1)`,
    with: `import blick

for ev in blick.watch(
    "screen", preset="high_recall",
):
    if ev.reason == "trigger":
        # Check the cropped area.
        qa_agent.check(ev.image)`,
    metrics: [
      { label: "First frame after it appears", without: "661 ms", with: "25 ms balanced · 20 ms high_recall" },
      { label: "Estimated LLM usage · balanced", usage: true, without: "53,360", with: "10,480 (−80.4%)" },
      { label: "Estimated LLM usage · high_recall", usage: true, without: "53,360", with: "12,661 (−76.3%)" },
      { label: "Elements caught", without: "6 / 6", with: "4 / 6 balanced · 5 / 6 high-recall" },
    ],
    limit: "All 3 notifications caught in 33 ms; one-second modals that appear with almost no motion can be missed.",
  },
  {
    id: "idle",
    tab: "Idle desktop watch",
    scene: "244 s real desktop session · 60% idle · blick-mcp wait_for_visual_change",
    without: `# Agent polls a screenshot every second
while not done:
    agent.look(screenshot())
    time.sleep(1)`,
    with: `# blick-mcp tool, called by the agent
wait_for_visual_change(
    source="screen", timeout_sec=300,
    preset="balanced",
)
# Returns a flag, box and crop.`,
    metrics: [
      { label: "Wake-ups while the screen was idle", without: "143", with: "18" },
      { label: "Median time to notice a change", without: "433 ms", with: "100 ms" },
      { label: "Estimated LLM usage", usage: true, without: "266,448", with: "68,759 (−74.2%)" },
    ],
    limit: "Blick noticed 60/96 changes within 1.5 s; 1 FPS eventually sees all 96. It does not notice new terminal text (0/5).",
  },
  {
    id: "edge",
    tab: "Multi-stream edge",
    scene: "8 × 720p H.264 streams · one process per stream · CPU only",
    without: `# Decode, convert to RGB, diff every frame
for frame in container.decode(stream):
    rgb = frame.to_ndarray(format="rgb24")
    score = cv2.absdiff(rgb, prev).mean()
    prev = rgb`,
    with: `import blick

for ev in blick.watch(
    "rtsp://cam-03/stream",
    decode_rgb=False,
):
    # Trigger time and region, no RGB.
    alert(
        ev.timestamp_sec, ev.roi_box
    )`,
    metrics: [
      { label: "Real-time 30 fps 720p streams (8 processes)", without: "14.4", with: "24.2" },
      { label: "CPU per frame, one stream", without: "5.58 ms", with: "3.35 ms" },
      { label: "Throughput vs RGB-diff", without: "1×", with: "1.5–1.7×" },
    ],
    limit: "Both level off past 4 processes: H.264 decoding dominates, and Blick still decodes to YUV to read motion vectors.",
  },
];

export const QUICKSTART = [
  {
    id: "py",
    tab: "Python SDK",
    code: `# pip install blick-sdk
import blick

for ev in blick.watch("recording.mp4", preset="balanced"):
    print(ev.timestamp_sec, ev.reason, ev.score, ev.roi_box)
    # ev.image -> ROI crop (or full frame) to send to your VLM`,
  },
  {
    id: "cli",
    tab: "CLI",
    code: `blick inspect recording.mp4 --preset balanced --burst 1 --out events.json
blick watch --source screen --preset balanced
blick bench recording.mp4`,
  },
  {
    id: "mcp",
    tab: "MCP server",
    code: `pip install "blick-sdk[mcp]"

# Connect the local Blick MCP server to Claude Code
claude mcp add blick -- blick-mcp

# Cursor (.cursor/mcp.json)
{ "mcpServers": { "blick": { "command": "blick-mcp" } } }

# Codex (~/.codex/config.toml)
[mcp_servers.blick]
command = "blick-mcp"

# Remote, for web chat apps: public video URLs only
blick-mcp --transport streamable-http --port 8000   # → /mcp`,
  },
];
