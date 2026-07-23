"""Stage 7 - talking avatar, in two passes.

Pass A (LivePortrait) transfers a real performance onto a still portrait, which
is where brows, squints and smiles come from. Audio-driven models cannot invent
those: audio carries no information about eyebrows, so they produce a talking
photo that blinks.

Pass B (MuseTalk) re-draws the mouth from the narration itself, so lip sync is
correct by construction. Driving the mouth from a human performance drifted by
up to a second - staying in time with someone else's speech for a minute is not
achievable in practice.

MuseTalk rather than Wav2Lip: Wav2Lip generates a 96x96 mouth and upscales it,
which reads as a blurred patch over a sharp face. MuseTalk edits in latent space
and keeps skin texture.

Both tools live in their own conda environments (conflicting numpy pins), so
they are invoked as subprocesses.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import Paths
from .utils import StageError, duration, ffmpeg, log, step


def run(cfg: dict) -> None:
    step("STAGE 7 - avatar")
    p = Paths(cfg)
    av = cfg["avatar"]

    if not av["enabled"]:
        log("avatar disabled in config", indent=1)
        return
    if not p.narration.exists():
        raise StageError("stage 4 output missing - run stage 4 first")

    photo = _resolve(cfg, av["photo"], "avatar.photo")
    driving = _resolve(cfg, av["driving_video"], "avatar.driving_video")

    _live_portrait(cfg, p, photo, driving)
    _muse_talk(cfg, p)


def _resolve(cfg: dict, value: str, label: str) -> Path:
    if not value:
        raise StageError(f"{label} is empty in config.yaml")
    path = Path(value)
    if not path.is_absolute():
        path = cfg["_root"] / path
    if not path.exists():
        raise StageError(f"{label} not found: {path}")
    return path


# ------------------------------------------------------- pass A: expressions
def _live_portrait(cfg: dict, p: Paths, photo: Path, driving: Path) -> None:
    lp = cfg["avatar"]["liveportrait"]
    repo, python = Path(lp["repo"]), Path(lp["python"])
    if not (repo / "inference.py").exists():
        raise StageError(f"LivePortrait not found at {repo}")
    if not python.exists():
        raise StageError(f"LivePortrait python not found at {python}")

    if p.lp_video.exists():
        log(f"reusing existing {p.lp_video.name}", indent=1)
        return

    # The driving clip must match the narration: LivePortrait output length
    # follows the driving video, and stage 8 aligns both to the narration.
    narr = duration(p.narration)
    trimmed = p.work / "_driving_trimmed.mp4"
    ffmpeg(["-i", str(driving), "-t", f"{narr:.3f}", "-an",
            "-r", str(cfg["fit"]["fps"]),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(trimmed)],
           desc=f"trimming driving video to {narr:.2f}s")

    out_dir = p.lp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log("LivePortrait: transferring facial motion", indent=1)
    proc = subprocess.run(
        [str(python), "inference.py",
         "-s", str(photo), "-d", str(trimmed), "-o", str(out_dir),
         "--flag_pasteback", "--flag_crop_driving_video"],
        cwd=str(repo), stderr=subprocess.PIPE, encoding="utf-8", errors="ignore")
    if proc.returncode != 0:
        (p.logs).mkdir(parents=True, exist_ok=True)
        (p.logs / "liveportrait.log").write_text(proc.stderr or "", encoding="utf-8")
        raise StageError(f"LivePortrait failed -> {p.logs / 'liveportrait.log'}")

    produced = [f for f in out_dir.glob("*.mp4") if "concat" not in f.name]
    if not produced:
        raise StageError(f"LivePortrait produced no video in {out_dir}")
    produced[0].replace(p.lp_video)
    log(f"-> {p.lp_video.name} ({duration(p.lp_video):.2f}s)", indent=1)


# ------------------------------------------------------------ pass B: mouth
def _muse_talk(cfg: dict, p: Paths) -> None:
    mt = cfg["avatar"]["musetalk"]
    repo, python = Path(mt["repo"]), Path(mt["python"])
    if not (repo / "scripts" / "inference.py").exists():
        raise StageError(f"MuseTalk not found at {repo}")

    cfg_path = repo / "configs" / "inference" / "pipeline.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        "task_0:\n"
        f' video_path: "{p.lp_video.as_posix()}"\n'
        f' audio_path: "{p.narration.as_posix()}"\n'
        f' bbox_shift: {mt["bbox_shift"]}\n',
        encoding="utf-8")

    shutil.rmtree(p.mt_dir, ignore_errors=True)
    args = [str(python), "-m", "scripts.inference",
            "--inference_config", str(cfg_path),
            "--unet_config", "models/musetalkV15/musetalk.json",
            "--unet_model_path", "models/musetalkV15/unet.pth",
            "--whisper_dir", "models/whisper",
            "--result_dir", str(p.mt_dir),
            "--bbox_shift", str(mt["bbox_shift"]),
            "--fps", str(mt["fps"]),
            # Small batches on purpose: 8 GB cards silently spill to system RAM
            # with the defaults and slow down by roughly 78x.
            "--batch_size", str(mt["batch_size"]),
            "--parsing_mode", mt["parsing_mode"]]
    if mt.get("use_float16"):
        args.append("--use_float16")

    log(f"MuseTalk: re-drawing mouth (bbox_shift={mt['bbox_shift']}, "
        f"batch={mt['batch_size']})", indent=1)
    proc = subprocess.run(args, cwd=str(repo), stderr=subprocess.PIPE,
                          encoding="utf-8", errors="ignore")
    if proc.returncode != 0:
        p.logs.mkdir(parents=True, exist_ok=True)
        (p.logs / "musetalk.log").write_text(proc.stderr or "", encoding="utf-8")
        raise StageError(f"MuseTalk failed -> {p.logs / 'musetalk.log'}")

    produced = [f for f in p.mt_dir.rglob("*.mp4") if not f.name.startswith("temp_")]
    if not produced:
        raise StageError(f"MuseTalk produced no video in {p.mt_dir}")
    produced[0].replace(p.avatar)

    if not cfg["project"]["keep_intermediate"]:
        shutil.rmtree(p.mt_dir, ignore_errors=True)   # holds GBs of PNG frames

    log(f"-> {p.avatar.name} ({duration(p.avatar):.2f}s)", indent=1)
