"""Stage 2 - remove dead air using word gaps, then remap the timeline.

Cutting on loudness (silencedetect) is imprecise: it fires inside words and
misses quiet speech. Word gaps are exact, so cuts land where nobody is talking.

Both video and audio are cut identically, and every word timing is remapped onto
the shortened timeline so later stages stay in sync.
"""
from __future__ import annotations

from .config import Paths
from .utils import (StageError, duration, encode_args, ffmpeg, filter_script,
                    log, read_json, step, write_json)


def run(cfg: dict) -> None:
    step("STAGE 2 - cut pauses")
    p = Paths(cfg)
    if not p.words.exists():
        raise StageError("stage 1 output missing - run stage 1 first")

    cp = cfg["cut_pauses"]
    pad_after, pad_before = cp["pad_after"], cp["pad_before"]
    threshold = pad_after + pad_before + cp["extra_gap"]

    data = read_json(p.words)
    words = [w for seg in data["segments"] for w in seg["words"]]
    src = p.source_video(cfg)
    total = duration(src)

    # ---- decide what to remove ------------------------------------------
    cuts: list[tuple[float, float]] = []
    if words[0]["start"] > cp["head_keep"]:
        cuts.append((0.0, words[0]["start"] - cp["head_keep"]))
    for a, b in zip(words, words[1:]):
        if b["start"] - a["end"] > threshold:
            cuts.append((a["end"] + pad_after, b["start"] - pad_before))
    if total - words[-1]["end"] > pad_after:
        cuts.append((words[-1]["end"] + pad_after, total))

    cuts = [(round(a, 3), round(b, 3)) for a, b in cuts if b - a > 0.05]
    removed = sum(b - a for a, b in cuts)
    log(f"{len(cuts)} cuts, removing {removed:.1f}s: "
        f"{total:.1f}s -> {total - removed:.1f}s", indent=1)

    # ---- keep ranges ------------------------------------------------------
    keep, prev = [], 0.0
    for a, b in cuts:
        if a > prev:
            keep.append((prev, a))
        prev = b
    if prev < total:
        keep.append((prev, total))
    keep = [(a, b) for a, b in keep if b - a > 0.02]

    # ---- remap timings ----------------------------------------------------
    def remap(t: float) -> float:
        shift = 0.0
        for a, b in cuts:
            if t >= b:
                shift += b - a
            elif t > a:
                return round(a - shift, 3)   # inside a cut: clamp to its start
        return round(t - shift, 3)

    segments = []
    for seg in data["segments"]:
        new_words = [{"w": w["w"], "start": remap(w["start"]), "end": remap(w["end"])}
                     for w in seg["words"]]
        if new_words:
            segments.append({"id": len(segments), "start": new_words[0]["start"],
                             "end": new_words[-1]["end"], "text": seg["text"],
                             "words": new_words})

    write_json(p.words_tight, {
        "duration": round(total - removed, 3),
        "source_duration": round(total, 3),
        "removed": round(removed, 3),
        "cuts": cuts,
        "n_segments": len(segments),
        "n_words": sum(len(s["words"]) for s in segments),
        "segments": segments,
    })

    # ---- cut video + audio together --------------------------------------
    parts = []
    for i, (a, b) in enumerate(keep):
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}];")
        parts.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}];")
    graph = ("".join(parts)
             + "".join(f"[v{i}][a{i}]" for i in range(len(keep)))
             + f"concat=n={len(keep)}:v=1:a=1[v][a]")

    ffmpeg([*["-i", str(src)],
            *filter_script(p.work / "_cut_filter.txt", graph),
            "-map", "[v]", "-map", "[a]",
            *encode_args(cfg),
            "-c:a", "aac", "-b:a", cfg["encode"]["audio_bitrate"],
            str(p.tight_video)],
           desc=f"re-encoding {len(keep)} kept ranges",
           log_file=p.logs / "cut_pauses.log")

    log(f"-> {p.tight_video.name} ({duration(p.tight_video):.2f}s)", indent=1)
