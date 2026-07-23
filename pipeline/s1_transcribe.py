"""Stage 1 - speech to text with WORD-level timestamps.

Word timings are the foundation for everything downstream: stage 2 cuts on the
gaps between words, and stage 3 maps translated blocks back to source ranges.
Segment-level timings are not precise enough for either.
"""
from __future__ import annotations

from .config import Paths
from .utils import StageError, ffmpeg, log, step, write_json


def run(cfg: dict) -> None:
    step("STAGE 1 - transcribe with word timestamps")
    p = Paths(cfg)
    src = p.source_video(cfg)
    tc = cfg["transcribe"]

    ffmpeg(["-i", str(src), "-ar", "16000", "-ac", "1", str(p.audio16k)],
           desc="extracting mono 16 kHz audio")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise StageError("faster-whisper is missing: pip install faster-whisper") from exc

    log(f"loading model '{tc['model']}' on {tc['device']}", indent=1)
    model = WhisperModel(tc["model"], device=tc["device"],
                         compute_type=tc["compute_type"],
                         cpu_threads=tc.get("cpu_threads", 8))

    log("transcribing (this is the slowest CPU step)", indent=1)
    segments, info = model.transcribe(
        str(p.audio16k),
        language=cfg["source"]["language"],
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": tc["vad_min_silence_ms"]},
        beam_size=5,
    )

    out_segments, words = [], []
    for seg in segments:
        seg_words = [
            {"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
            for w in (seg.words or [])
        ]
        if not seg_words:
            continue
        words.extend(seg_words)
        out_segments.append({
            "id": len(out_segments),
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
            "words": seg_words,
        })

    if not words:
        raise StageError("no speech recognised - check source.language")

    gaps = [
        {"after": a["w"], "start": a["end"], "end": b["start"],
         "dur": round(b["start"] - a["end"], 3)}
        for a, b in zip(words, words[1:]) if b["start"] - a["end"] > 0.15
    ]
    silence = sum(g["dur"] for g in gaps)

    write_json(p.words, {
        "language": info.language,
        "duration": round(info.duration, 3),
        "n_segments": len(out_segments),
        "n_words": len(words),
        "segments": out_segments,
        "gaps": gaps,
    })

    log(f"{len(out_segments)} segments, {len(words)} words", indent=1)
    log(f"pauses > 0.15s: {len(gaps)}, total silence {silence:.1f}s "
        f"of {info.duration:.1f}s ({100 * silence / max(info.duration, 1):.0f}%)", indent=1)
    log(f"-> {p.words.name}", indent=1)
