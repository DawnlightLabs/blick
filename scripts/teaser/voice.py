"""Generate the teaser voiceover with Qwen3-TTS-VoiceDesign, in one pass so the voice stays the same.

Run with a Python that has `qwen-tts` and CUDA torch, for example:

    D:/Programming/03_Projects/oscar-downloads/venv/Scripts/python.exe scripts/teaser/voice.py \
        --model D:/Programming/03_Projects/oscar-downloads/models/qwen3-tts-voicedesign --takes 3

Writes scripts/teaser/tmp/vo/take_N.wav. Run align.py on a take, then copy the take and its
.timing.json to scripts/teaser/voiceover.wav / voiceover.timing.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tmp" / "vo"

VOICE = (
    "A warm male narrator in his early thirties with a clear, slightly low voice. "
    "Calm and confident, like a product launch film: plain delivery, no hype, "
    "a natural conversational pace that lets each sentence land."
)
PAUSE = 0.35  # cap on any pause; render.py spaces the lines itself


def tighten(wav, rate: int):
    """Cap every pause at PAUSE, so a stray long breath does not end up in the film."""
    import numpy as np

    hop = int(rate * 0.01)
    rms = np.sqrt(np.convolve(wav**2, np.ones(hop) / hop, mode="same"))[::hop]
    quiet = rms < 10 ** (-38 / 20)
    out, last, i = [], 0, 0
    while i < len(quiet):
        j = i
        while j < len(quiet) and quiet[j] == quiet[i]:
            j += 1
        if quiet[i] and i > 0 and j < len(quiet) and (j - i) * 0.01 > PAUSE:
            out += [wav[last:i * hop], np.zeros(int(PAUSE * rate), dtype=wav.dtype)]
            last = j * hop
        i = j
    out.append(wav[last:])
    return np.concatenate(out)


def main() -> None:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="local Qwen3-TTS-VoiceDesign directory")
    parser.add_argument("--takes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    lines = json.loads((HERE / "voiceover.json").read_text(encoding="utf-8"))
    text = "\n".join(line["say"].replace(" / ", " ") for line in lines)
    model = Qwen3TTSModel.from_pretrained(args.model, device_map="cuda:0", dtype=torch.bfloat16)
    OUT.mkdir(parents=True, exist_ok=True)
    for take in range(args.takes):
        torch.manual_seed(args.seed + take)
        wavs, rate = model.generate_voice_design(text=text, instruct=VOICE, language="English")
        raw = wavs[0].astype("float32")
        tight = tighten(raw, rate)
        path = OUT / f"take_{take + 1}.wav"
        sf.write(path, tight, rate)
        print(f"{path.name}: {len(raw) / rate:.1f} s raw, {len(tight) / rate:.1f} s tight", flush=True)


if __name__ == "__main__":
    main()
