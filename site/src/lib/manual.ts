export const base = "https://blick.dawnlightlabs.com";
export const endpoint = "https://mcp.blick.dawnlightlabs.com/mcp";
export const sample = base + "/proof/source.mp4";
export const setup = `Set up Blick for me using ${base}/docs.md. Check my OS, Python version and active agent client. Use an isolated Python 3.10+ environment with compatible wheels and install "blick-sdk[mcp]==1.0.0" from PyPI. Preserve existing settings. Register the absolute path of blick-mcp as a local stdio server named blick in this client if supported. Use only the public sample ${sample} for testing. Call inspect_video with burst 3 and output sheet, verify the timestamped JPEG, then tell me what changed, any restart needed and how to undo it. Never upload private files, read credentials or capture my screen for this setup. If you cannot run commands or edit client settings, give me exact steps instead.`;
export const tryIt = `Use the connected Blick tool inspect_video with default arguments on its bundled payment sample. Read the image from left to right. Describe what changed and give the timestamps. If you cannot see the image, say so.`;

export type Part = string | {label: string, code: string};
export type Chapter = {id:string,title:string,parts:Part[]};
export const chapters:Chapter[] = [
  {id:"start",title:"Start with one second",parts:[
    "Blick sits between an H.264 recording and a vision model. It reads motion on the CPU and delivers selected images. You choose the model that interprets them. The SDK runs locally and needs no inference API key.",
    "For a quick look, save the payment sample as source.mp4. In an activated virtual environment with Python 3.10 or newer, run these commands. The first selection downloads Blick-Nano 1 from Hugging Face.",
    {label:"Terminal",code:`python -m pip install blick-sdk
blick sheet source.mp4 selected.jpg --burst 3`},
    "Open selected.jpg. In our run the payment triggered at 0.033 s, followed by crops at 0.133 s and 0.300 s. These are selected moments. For the complete one-second transition use dense mode."
  ]},
  {id:"hosted",title:"Try it in a chat",parts:[
    "In a client that supports remote MCP, add a custom connector named Blick with Streamable HTTP and the URL below. Choose no authentication for the bundled demo, enable the tool in a conversation and paste the sample request. No Python install is needed.",
    {label:"Server URL",code:endpoint},{label:"Sample request",code:tryIt},
    "ChatGPT and Claude users need access to custom connectors. Gemini users need custom connected apps. Availability varies by account, region and workspace. If the client does not expose remote tools or images, run the local CLI and attach selected.jpg yourself.",
    "Anonymous requests can inspect only the built-in sample. Other clips require a server-issued bearer key in a client that supports custom headers. There is no public sign-up or OAuth flow. Use local MCP or self-host if you need independent access. Keep keys in client secrets, never in a chat or URL.",
    {label:"Authenticated HTTP header",code:"Authorization: Bearer <your-server-key>"},
    "Hosted inputs must be direct public HTTPS links to H.264 MP4 files, up to 50 MiB, 240 seconds and 1920 × 1080 pixels. Downloads have a 30 second budget. The service stops collecting after the requested tiles fill and reports truncation. A long clip may hit a processing timeout. Split it before retrying.",
    "The hosted server downloads the clip to temporary storage, returns a JPEG and JSON, then removes the temporary file. Your client and model provider may retain tool results. Use local processing for sensitive recordings. Hosted mode has no desktop access or session history."
  ]},
  {id:"local",title:"Connect a local agent",parts:[
    "Use this path for files on your computer and for desktop capture. Install the optional MCP dependency in your environment. Find the executable with where.exe blick-mcp on Windows or command -v blick-mcp on macOS and Linux.",
    {label:"Terminal",code:'python -m pip install "blick-sdk[mcp]"'},
    "Choose one client below. Replace blick-mcp with its absolute path if the client runs outside your environment. Merge the entry into your existing configuration and reload the client. For Windows JSON paths, use forward slashes or escape backslashes.",
    {label:"Claude Code",code:"claude mcp add blick -- blick-mcp"},
    {label:"Codex · ~/.codex/config.toml",code:'[mcp_servers.blick]\ncommand = "blick-mcp"'},
    {label:"Cursor · .cursor/mcp.json or Claude Desktop configuration",code:'{\n  "mcpServers": {\n    "blick": { "command": "blick-mcp", "args": [] }\n  }\n}'},
    "Confirm that the client lists inspect_video, wait_for_visual_change and get_recent_keyframes. Try the sample before opening a private recording. The images returned by a local tool may still reach the chat provider.",
    "To remove Blick, delete only its server entry, restart the client and run python -m pip uninstall blick-sdk in the environment you installed it in."
  ]},
  {id:"tools",title:"MCP tool reference",parts:[
    "inspect_video scans a recording. Local mode requires path, defaults to balanced, burst 1, max_frames 30 and output frames. Hosted mode defaults to the sample, balanced, burst 3, max_frames 12 and output sheet.",
    {label:"inspect_video · arguments",code:JSON.stringify({path:sample,preset:"balanced",burst:3,max_frames:12,output:"sheet"},null,2)},
    "frames returns individual JPEGs. sheet groups up to 30 selected crops with timestamps. dense_sheet takes consecutive full frames from the start, bypassing selection. Hosted tools return sheets only. Check sheet.truncated and timestamps_sec before describing coverage.",
    "wait_for_visual_change returns the first motion trigger or a timeout. The local tool defaults to screen, 30 seconds, burst 1 and frames. It can also read a file or RTSP stream. The hosted tool searches a recording, accepts timeout_sec from 1 to 60 and defaults to a three-frame sheet.",
    {label:"Local only · after screen permission",code:'{"source":"screen","timeout_sec":15,"burst":3,"output":"sheet"}'},
    "get_recent_keyframes is local only. It returns recent selections from the running process, newest last. The default limit is 5 and the buffer holds up to 50 events. Restarting the server clears it.",
    "inspect_attachment is hosted only. It accepts a video object with file_id and download_url plus optional file_name and mime_type. The client must explicitly hand off an authorized temporary HTTPS URL. This requires a bearer key. A file attached to an ordinary chat is not automatically accessible. Native attachment support varies by client.",
    "The tool selects visual evidence. It does not transcribe speech, caption the clip or monitor the screen continuously between calls."
  ]},
  {id:"python",title:"Python SDK",parts:[
    "Install blick-sdk and import blick. Use watch for an iterator or BlickWatcher when you also need the final stats. This example keeps image processing on your machine.",
    {label:"Python",code:`import blick
from PIL import Image

watcher = blick.BlickWatcher(
    "source.mp4", preset="balanced", burst=3, crop_roi=True
)
for event in watcher:
    print(event.to_dict())
    if event.image is not None:
        Image.fromarray(event.image).save(f"frame-{event.frame_index}.jpg")
print(watcher.stats)`},
    "event.image is the selected RGB array. event.burst_frames contains follow-ups with times in burst_timestamps. timestamp_sec is relative to the clip, roi_box gives pixel bounds, cropped indicates whether a smaller region was used, and reason is trigger or heartbeat.",
    "Set decode_rgb=False when you only need timing and boxes. Set crop_roi=False to preserve full-frame context. cap_seconds limits source time and max_wall_sec limits processing time. Supply model_path for a local ONNX checkpoint.",
    {label:"Python · make one image",code:`import blick

sheet = blick.ContactSheet(max_frames=12)
for event in blick.watch("source.mp4", burst=3):
    sheet.add_event(event)
    if sheet.truncated:
        break
image = sheet.render()
if image is not None:
    image.save("sheet.jpg")
print(sheet.metadata())`}
  ]},
  {id:"cli",title:"Command line",parts:[
    "Use inspect for event metadata, sheet for a visual summary, watch for a live source and bench for local CPU measurements. Replace source.mp4 with your own recording.",
    {label:"Shell",code:`blick inspect source.mp4 --out events.json --save-frames frames
blick sheet source.mp4 selected.jpg --max-frames 12 --burst 3
blick sheet source.mp4 dense.jpg --dense --max-frames 30
blick bench source.mp4
blick --help`},
    "Screen capture needs FFmpeg on PATH, a supported display and screen-recording permission. Run the next command only when you are ready to share the visible desktop with the local process. Stop with Ctrl+C.",
    {label:"Local desktop · 15 seconds",code:"blick watch --source screen --duration 15"},
    "For unsupported video codecs, convert a copy first. Transcoding changes the motion vectors and can affect which frames are selected.",
    {label:"FFmpeg",code:"ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p -an source-h264.mp4"}
  ]},
  {id:"selection",title:"Choose what to send",parts:[
    "Balanced starts at a 0.45 trigger threshold, a 0.5 s cooldown and a 6 s heartbeat. Start here for general video questions.",
    "High recall (high_recall) lowers the threshold to 0.35 and cooldown to 0.25 s. The heartbeat stays at 6 s. Try it when missing an event costs more than sending extra frames.",
    "Ultra saver (ultra_saver) raises the threshold to 0.60 and cooldown to 0.75 s, with a 10 s heartbeat. Test it on long, mostly static recordings.",
    "Burst 1 sends the trigger. Burst 2 also targets +100 ms. Burst 3 adds +250 ms. The actual times depend on available frames. Set max_idle_sec=None in Python to disable periodic frames only when missing static context is acceptable.",
    "For a UI animation, start with a burst and inspect the sheet. For exact reconstruction, cut the relevant second and use dense mode. For a desktop agent, wait for a change instead of polling. For multiple streams, use a separate watcher and model session per concurrent stream."
  ]},
  {id:"hosting",title:"Run your own server",parts:[
    "The PyPI server supports stateless Streamable HTTP. Bind it to loopback for development. Its remote tools accept public HTTP or HTTPS video URLs only. It does not provide the Dawnlight deployment’s bearer gate or attachment adapter.",
    {label:"Terminal",code:`python -m pip install "blick-sdk[mcp]"
blick-mcp --transport streamable-http --host 127.0.0.1 --port 8000`},
    "Connect a local HTTP client to http://127.0.0.1:8000/mcp. For internet access use HTTPS, authentication, quotas and outbound traffic controls. The repository’s hosted directory includes the Vercel entry point and deployment notes."
  ]},
  {id:"help",title:"Troubleshooting",parts:[
    "No tool listed? Confirm the executable path and restart the agent. For remote access, check the URL ends in /mcp and your client supports Streamable HTTP. A browser GET is not an MCP handshake.",
    "No image? Check the codec, duration and motion. A static clip shorter than the heartbeat may produce nothing. Try dense mode locally to see the first frames. Some clients show text but omit image tool results.",
    "Download error? Use a direct file link, not a video player page. Check size and expiry. If the service is busy or rate limited, wait a minute or run locally.",
    "Missing text or fast flashes? Read logs directly for terminal output. Very brief effects, static content and changes with weak motion vectors can be missed. Compare against a fixed-rate baseline on your own clips.",
    "Token savings depend on image pricing, task and model. Compare the same prompts and count provider-reported usage. A recording already processed by the chat model cannot be retroactively discounted."
  ]}
];

export const resources = [
  ["Source", "https://github.com/DawnlightLabs/blick"],
  ["PyPI", "https://pypi.org/project/blick-sdk/"],
  ["Model", "https://huggingface.co/DawnlightLabs/blick-nano"],
  ["Release", "https://doi.org/10.5281/zenodo.25155962"],
  ["Research", base+"/research"],
  ["Use cases", base+"/applications"]
];
export const index = [
  "# Blick by Dawnlight Labs",
  "> Blick-Nano 1 · SDK v1.0.0 · Apache-2.0. Select H.264 video frames on CPU for a vision model.",
  "## Documentation",
  "[Full Markdown guide]("+base+"/docs.md)\n[Original sample]("+sample+")\n[Hosted MCP]("+endpoint+") · Streamable HTTP POST. Only the bundled sample is anonymous.",
  chapters.map(c=>"- ["+c.title+"]("+base+"/docs#"+c.id+")").join("\n"),
  "## Resources",
  resources.map(([name,url])=>"- ["+name+"]("+url+")").join("\n")
].join("\n\n");
export const manual = [index,"## Optional agent setup request",setup,...chapters.flatMap(c=>[
  "## "+c.title,...c.parts.map(p=>typeof p==="string"?p:p.label+"\n\n```\n"+p.code+"\n```")
])].join("\n\n")+"\n";
