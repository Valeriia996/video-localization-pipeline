"""Stage 4 - narration via ElevenLabs, at natural pace.

Two decisions here were learned the hard way:

1. Blocks are synthesised continuously and never time-stretched. An earlier
   version squeezed each phrase into the original speaker's timing, which
   produced audible rushing on long phrases and silence on short ones.

2. The post-filter is deliberately minimal. Adding loudnorm raised the noise
   floor by ~9 dB along with the voice, and afftdn removed nothing audible.
   Residual room tone baked into cloned voices is handled by Audio Isolation,
   which is a separation model rather than a filter - the only thing that
   removed noise sitting *under* speech.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from .config import Paths, load_env, require_key
from .utils import (StageError, duration, ffmpeg, log, mean_volume, read_json,
                    step, write_json)

API = "https://api.elevenlabs.io/v1"


def run(cfg: dict) -> None:
    step("STAGE 4 - synthesise narration")
    p = Paths(cfg)
    if not p.blocks.exists():
        raise StageError("stage 3 output missing - run stage 3 first")

    env = load_env()
    key = require_key(env, "ELEVENLABS_API_KEY")
    tts = cfg["tts"]
    voice_id = tts.get("voice_id") or _stored_voice(p)

    blocks = read_json(p.blocks)["blocks"]
    p.tts_dir.mkdir(parents=True, exist_ok=True)

    billed = 0
    for b in blocks:
        raw = p.tts_dir / f"b{b['id']:02d}.mp3"
        if not raw.exists():
            _synth(key, voice_id, tts, b["text"], raw)
        billed += len(b["text"])

        clean = p.tts_dir / f"b{b['id']:02d}_clean.wav"
        ffmpeg(["-i", str(raw), "-af", tts["clean_filter"], str(clean)])
        b["audio"] = str(clean)
        b["dur"] = round(duration(clean), 3)

        src_len = b["src_end"] - b["src_start"]
        verdict = "faster" if b["dur"] < src_len else "slower"
        log(f"block {b['id']:>2}: {b['dur']:6.2f}s  (source {src_len:5.2f}s, {verdict})",
            indent=1)

    _assemble(cfg, p, blocks)

    if tts.get("audio_isolation"):
        _isolate(key, p)
    else:
        p.narration_raw.replace(p.narration)

    total = duration(p.narration)
    log(f"narration {total:.2f}s, billed {billed} characters", indent=1)
    log(f"voice/hiss margin: "
        f"{mean_volume(p.narration, 'bandpass=f=1000:width_type=o:w=2') - mean_volume(p.narration, 'highpass=f=7000'):.1f} dB "
        f"(indicative only - judge by ear)", indent=1)
    log(f"-> {p.narration.name}", indent=1)


def _stored_voice(p: Paths) -> str:
    if p.voice_id.exists():
        vid = p.voice_id.read_text(encoding="utf-8").strip()
        if vid:
            return vid
    raise StageError(f"set tts.voice_id in config.yaml, or write it to {p.voice_id}")


def _synth(key: str, voice_id: str, tts: dict, text: str, out: Path) -> None:
    body = json.dumps({
        "text": text,
        "model_id": tts["model"],
        "voice_settings": tts["voice_settings"],
    }).encode()
    req = urllib.request.Request(
        f"{API}/text-to-speech/{voice_id}", data=body, method="POST",
        headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        out.write_bytes(urllib.request.urlopen(req, timeout=180).read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:300]
        if exc.code == 402:
            raise StageError("ElevenLabs: library voices need a paid plan.\n" + detail)
        raise StageError(f"ElevenLabs HTTP {exc.code}: {detail}") from exc


def _assemble(cfg: dict, p: Paths, blocks: list[dict]) -> None:
    """Lay blocks end to end with fixed gaps.

    Built with concat over silence inputs rather than amix+adelay: older ffmpeg
    rejects amix's 'normalize' option, and mixing risks gain changes anyway.
    """
    tts = cfg["tts"]
    gap, lead = tts["gap"], tts["lead"]

    timeline, t = [], lead
    for i, b in enumerate(blocks):
        timeline.append({"id": b["id"], "audio_start": round(t, 3),
                         "audio_end": round(t + b["dur"], 3),
                         "src_start": b["src_start"], "src_end": b["src_end"],
                         "text": b["text"]})
        t += b["dur"] + (gap if i < len(blocks) - 1 else 0)

    silence = "anullsrc=channel_layout=stereo:sample_rate=44100"
    args, order = [], 0
    args += ["-f", "lavfi", "-t", str(lead), "-i", silence]; order += 1
    for i, b in enumerate(blocks):
        args += ["-i", b["audio"]]; order += 1
        if i < len(blocks) - 1:
            args += ["-f", "lavfi", "-t", str(gap), "-i", silence]; order += 1

    graph = ("".join(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo[x{i}];"
                     for i in range(order))
             + "".join(f"[x{i}]" for i in range(order))
             + f"concat=n={order}:v=0:a=1[a]")

    ffmpeg([*args, "-filter_complex", graph, "-map", "[a]",
            "-ar", "44100", "-ac", "2", str(p.narration_raw)],
           desc="assembling narration track")

    write_json(p.narration_map, {"total": round(t, 3), "gap": gap, "lead": lead,
                                 "blocks": timeline})


def _isolate(key: str, p: Paths) -> None:
    """Strip room tone that filters cannot reach."""
    try:
        import requests
    except ImportError as exc:
        raise StageError("pip install requests (needed for audio isolation)") from exc

    log("running Audio Isolation", indent=1)
    with open(p.narration_raw, "rb") as fh:
        resp = requests.post(f"{API}/audio-isolation", headers={"xi-api-key": key},
                             files={"audio": (p.narration_raw.name, fh, "audio/wav")},
                             timeout=900)
    if resp.status_code != 200:
        raise StageError(f"audio isolation HTTP {resp.status_code}: {resp.text[:300]}")

    tmp = p.work / "_isolated.raw"
    tmp.write_bytes(resp.content)
    ffmpeg(["-i", str(tmp), "-ar", "44100", "-ac", "2", str(p.narration)])
    tmp.unlink(missing_ok=True)
