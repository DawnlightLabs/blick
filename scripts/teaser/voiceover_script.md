# Blick teaser voiceover (35 s)

The lines match the burned-in captions in `captions.json`, so the cut reads the same with sound on or off.
Each window is the time the caption is on screen. Speak calmly, at about 2.5 words a second; there is
room to breathe between lines.

| Time | Beat | Line |
| --- | --- | --- |
| 0.3 – 4.6 | The problem | At one frame per second, your vision model pays for every second, even when nothing moves. |
| 4.9 – 6.9 | The problem | Then a one-second animation flies past, and one FPS keeps one frame of thirty. |
| 7.3 – 11.8 | The decision | Blick reads motion vectors on the CPU. While the screen is still, it sends nothing. |
| 12.0 – 14.3 | The decision | When motion starts, it wakes and crops the active region, |
| 14.5 – 17.8 | The decision | then hands your model one contact sheet of the whole second. |
| 18.3 – 22.4 | Same result, cheaper | From that one sheet, the model recreated a comparable animation. |
| 22.8 – 26.8 | Same result, cheaper | On Video-MME, higher accuracy with forty-one point nine percent fewer prompt tokens. |
| 27.3 – 30.6 | Get started | Open source. One install, as a Python SDK or an MCP server. |
| 31.0 – 34.5 | End card | Blick-Nano 1. Peripheral vision for AI. |

The end-card line has no caption; the card itself shows the words.

## Recording and muxing

1. Record one take, starting the line at 0.3 s (count in from the start of the recording). WAV or M4A both work.
2. From the repo root:

   ```
   python scripts/teaser/render.py --audio path/to/voiceover.wav
   ```

   This keeps the rendered picture, normalises the voice to −16 LUFS (−1.5 dBTP), and writes
   `site/public/demos/blick_teaser.mp4` in place. A take shorter than 35 s is padded with silence; a
   longer one is cut at the last frame (`-shortest`). Add `--render` to rebuild the picture as well.
3. If a line runs long, move its window in `captions.json`, run `python scripts/teaser/render.py`, then
   mux again.
