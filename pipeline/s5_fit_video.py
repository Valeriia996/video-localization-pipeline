"""Stage 5 - fit the video to the finished narration, block by block.

The narration is authoritative. Each block owns a source range, and that range
is time-scaled so it lasts exactly as long as its spoken phrase plus the gap
after it. Inside every block, "what is said" stays aligned with "what is shown".

The opposite approach - stretching audio into the original timing - is what made
the first attempt sound rushed in places and empty in others.
"""
from __future__ import annotations

from .config import Paths
from .utils import (StageError, duration, encode_args, ffmpeg, filter_script,
                    log, read_json, step)


def run(cfg: dict) -> None:
    step("STAGE 5 - fit video to narration")
    p = Paths(cfg)
    for need in (p.tight_video, p.narration, p.narration_map):
        if not need.exists():
            raise StageError(f"missing {need.name} - run earlier stages first")

    fit = cfg["fit"]
    blocks = read_json(p.narration_map)["blocks"]
    total = duration(p.narration)
    vdur = duration(p.tight_video)
    log(f"video {vdur:.2f}s -> narration {total:.2f}s", indent=1)

    segments: list[tuple[float, float, float, str]] = []
    lead = blocks[0]["audio_start"]
    if blocks[0]["src_start"] > 0.01 and lead > 0.01:
        segments.append((0.0, blocks[0]["src_start"], lead, "lead"))
    for i, b in enumerate(blocks):
        nxt = blocks[i + 1]["audio_start"] if i + 1 < len(blocks) else total
        end = min(b["src_end"], vdur)
        segments.append((b["src_start"], end, nxt - b["audio_start"], f"b{b['id']}"))

    parts, n, warnings = [], 0, []
    log(f"{'seg':<7}{'source':>15}{'target':>9}{'speed':>8}", indent=1)
    for start, end, target, name in segments:
        src_len = end - start
        if src_len <= 0.02 or target <= 0.02:
            continue
        speed = src_len / target
        if speed > fit["warn_speed_above"] or speed < fit["warn_speed_below"]:
            warnings.append((name, speed))
        log(f"{name:<7}{start:>6.2f}-{end:<8.2f}{target:>8.2f}s{speed:>7.2f}x", indent=1)
        parts.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},"
                     f"setpts=(PTS-STARTPTS)/{speed:.6f},fps={fit['fps']}[v{n}];")
        n += 1

    graph = ("".join(parts) + "".join(f"[v{i}]" for i in range(n))
             + f"concat=n={n}:v=1:a=0[v]")

    ffmpeg([*["-i", str(p.tight_video), "-i", str(p.narration)],
            *filter_script(p.work / "_fit_filter.txt", graph),
            "-map", "[v]", "-map", "1:a",
            *encode_args(cfg),
            "-c:a", "aac", "-b:a", cfg["encode"]["audio_bitrate"],
            "-shortest", str(p.fitted)],
           desc="rendering fitted video", log_file=p.logs / "fit_video.log")

    log(f"-> {p.fitted.name} ({duration(p.fitted):.2f}s)", indent=1)
    if warnings:
        log("aggressive speed on: "
            + ", ".join(f"{n} {s:.2f}x" for n, s in warnings), indent=1)
        log("consider lengthening those phrases or trimming their video instead",
            indent=1)
