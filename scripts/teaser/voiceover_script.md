# Blick launch film voiceover

The film (about 64 s) is timed to the voice, which plays at its natural speed. The script lives in
`voiceover.json`:

- `say` is what is read aloud. ` / ` splits a line into caption phrases.
- `caption` is what is burned in, with the same ` / ` splits (an empty caption shows nothing).
- `shot` names the shot the line opens.
- `after` is the pause the film leaves after the line. The last one is how long the end card holds.

| Shot | Say |
| --- | --- |
| wall | Most AI watches video one frame every second. |
| wall | On a quiet screen, that's the same picture, over and over, and you pay for each one. |
| miss | When something fast happens, it catches a single moment. |
| vectors | Blick reads the motion vectors already inside H.264 video, on your CPU. |
| asleep | While nothing moves, it stays asleep. |
| wake | When something moves, it wakes, crops to the action, and packs the whole second into one sheet. |
| rebuilt | Given only that sheet, a model rebuilt the animation. |
| accuracy | On Video-MME, accuracy went up, with nearly forty-two percent fewer prompt tokens. |
| model | All from a 2.35 megabyte model, at under a millisecond a frame. |
| fits | Use it for desktop agents, UI tests, and video pipelines that pay by the frame. |
| end | Blick-Nano One. Open source. Pip install blick-sdk. |

## 1. A voice

The default voice comes from Qwen3-TTS-VoiceDesign, which reads the whole script in one pass so the
voice stays the same. It caps any pause at 0.35 s:

```
D:/Programming/03_Projects/oscar-downloads/venv/Scripts/python.exe scripts/teaser/voice.py --model D:/Programming/03_Projects/oscar-downloads/models/qwen3-tts-voicedesign --takes 3
```

Takes go to `scripts/teaser/tmp/vo/`. To use your own voice instead, record the lines in order, in
one take.

## 2. Align it

`align.py` transcribes the take with Parakeet (sherpa-onnx). It reports how well the read matches
the script and writes `<take>.timing.json`: for each line, where the speech starts and stops, and
where each caption phrase starts.

```
python scripts/teaser/align.py path/to/take.wav --asr D:/Programming/03_Projects/oscar-downloads/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
```

## 3. Render

Copy the take and its timing file to `scripts/teaser/voiceover.wav` and
`scripts/teaser/voiceover.timing.json`, then run:

```
python scripts/teaser/render.py
```

To use a take kept somewhere else, with its `.timing.json` beside it, run:

```
python scripts/teaser/render.py --audio path/to/take.wav
```

`render.py` cuts each line out of the read and lays it on the film with its `after` pause. Shots
and captions follow those times. It mixes in the shutter clicks and the wake tone, then normalises
to −16 LUFS.
