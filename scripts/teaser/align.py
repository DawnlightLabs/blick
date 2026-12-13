"""Find where each voiceover line and caption phrase starts, by transcribing the read with Parakeet.

    python scripts/teaser/align.py take.wav --asr D:/.../sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8

Needs `sherpa-onnx` and `soundfile`. Prints how well the read matches the script, and writes
<take>.timing.json next to the audio: per line in voiceover.json, {start, end, chunks}, where end is
where the speech actually stops and chunks are the start times of its " / " caption phrases.
render.py cuts the lines out at these times and lays them on the film's own spacing.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def transcribe(audio: Path, asr: Path) -> list[tuple[str, float]]:
    import numpy as np
    import sherpa_onnx
    import soundfile as sf

    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(asr / "encoder.int8.onnx"), decoder=str(asr / "decoder.int8.onnx"),
        joiner=str(asr / "joiner.int8.onnx"), tokens=str(asr / "tokens.txt"),
        model_type="nemo_transducer", num_threads=4)
    wav, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    stream = rec.create_stream()
    stream.accept_waveform(rate, np.ascontiguousarray(wav[:, 0]))
    rec.decode_stream(stream)
    words: list[tuple[str, float]] = []
    for tok, at in zip(stream.result.tokens, stream.result.timestamps):
        if tok.startswith(" ") or not words:
            words.append((tok.strip(), at))
        else:
            words[-1] = (words[-1][0] + tok, words[-1][1])
    return words


def speech_end(audio: Path, after: float, limit: float) -> float:
    """First point after `after` where the read goes quiet for 0.15 s (or `limit`)."""
    import numpy as np
    import soundfile as sf

    wav, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    hop = int(rate * 0.01)
    x = wav[:, 0]
    rms = np.sqrt(np.convolve(x**2, np.ones(hop) / hop, mode="same"))[::hop]
    quiet = rms < max(10 ** (-42 / 20), rms.max() * 10 ** (-36 / 20))
    i, end = int(after * 100), int(limit * 100)
    while i < end:
        if quiet[i:i + 15].all():
            return min(i / 100 + 0.04, limit)
        i += 1
    return limit


def align(audio: Path, asr: Path) -> list[dict]:
    lines = json.loads((HERE / "voiceover.json").read_text(encoding="utf-8"))
    heard = transcribe(audio, asr)
    # One entry per spoken word: (normalised word, line, chunk).
    script = [(norm(w), i, c) for i, line in enumerate(lines)
              for c, chunk in enumerate(line["say"].split(" / ")) for w in chunk.split()]
    match = difflib.SequenceMatcher(a=[w for w, _, _ in script], b=[norm(w) for w, _ in heard],
                                    autojunk=False)
    times: dict[tuple[int, int], list[float]] = {}
    for block in match.get_matching_blocks():
        for k in range(block.size):
            _, i, c = script[block.a + k]
            times.setdefault((i, c), []).append(heard[block.b + k][1])
    print(f"Heard: {' '.join(w for w, _ in heard)}")
    print(f"Match with script: {match.ratio():.0%}")
    missing = [i + 1 for i in range(len(lines)) if (i, 0) not in times]
    if missing:
        raise SystemExit(f"Could not place the start of line(s) {missing}; record or generate again.")
    length = sf_duration(audio)
    starts = [min(times[(i, 0)]) for i in range(len(lines))]
    timing = []
    for i, line in enumerate(lines):
        nxt = starts[i + 1] - 0.05 if i + 1 < len(lines) else length
        last = max(t for (j, _), ts in times.items() if j == i for t in ts)
        chunks = []
        for c in range(len(line["say"].split(" / "))):
            # An unheard phrase starts where the one before it did; the caption just holds longer.
            chunks.append(round(min(times[(i, c)]) - 0.06, 3) if (i, c) in times else chunks[-1])
        timing.append({"start": round(max(0.0, starts[i] - 0.1), 3),
                       "end": round(speech_end(audio, last + 0.12, nxt), 3),
                       "chunks": chunks})
    return timing


def sf_duration(audio: Path) -> float:
    import soundfile as sf

    info = sf.info(str(audio))
    return info.frames / info.samplerate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--asr", type=Path, required=True, help="Parakeet TDT sherpa-onnx directory")
    args = parser.parse_args()
    timing = align(args.audio, args.asr)
    out = args.audio.with_suffix(".timing.json")
    out.write_text(json.dumps(timing, indent=1), encoding="utf-8")
    for i, t in enumerate(timing, 1):
        print(f"  line {i}: {t['start']:5.2f} – {t['end']:5.2f}  phrases at {t['chunks']}")
    print("Wrote", out)


if __name__ == "__main__":
    main()
