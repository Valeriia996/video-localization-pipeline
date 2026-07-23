"""Shared helpers: ffmpeg wrappers, probing, logging, path handling."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Windows consoles default to cp1252 and blow up on Cyrillic / progress bars.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
# Anaconda ships two OpenMP runtimes; without this faster-whisper aborts on import.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# --------------------------------------------------------------------------- log
_T0 = time.time()


def log(msg: str, indent: int = 0) -> None:
    stamp = f"{time.time() - _T0:7.1f}s"
    print(f"[{stamp}] {'  ' * indent}{msg}", flush=True)


def step(title: str) -> None:
    log("")
    log("=" * 68)
    log(title)
    log("=" * 68)


class StageError(RuntimeError):
    """Raised when a stage cannot continue."""


# ------------------------------------------------------------------------ ffmpeg
def _tool(name: str) -> str:
    exe = shutil.which(name)
    if exe:
        return exe
    # conda installs land in Library/bin, which is often missing from PATH
    guess = Path(sys.prefix) / "Library" / "bin" / f"{name}.exe"
    if guess.exists():
        return str(guess)
    raise StageError(f"{name} not found. Install it: conda install -c conda-forge ffmpeg")


def run(cmd: list[str], *, desc: str = "", log_file: Path | None = None) -> None:
    """Run a subprocess, capturing stderr to a file on failure.

    stderr is decoded with errors='ignore': ffmpeg emits bytes that are not
    valid in the console codepage and would otherwise raise UnicodeDecodeError.
    """
    if desc:
        log(desc, indent=1)
    proc = subprocess.run(cmd, stderr=subprocess.PIPE, encoding="utf-8", errors="ignore")
    if proc.returncode != 0:
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text(proc.stderr or "", encoding="utf-8")
            raise StageError(f"command failed ({desc or cmd[0]}) -> {log_file}")
        tail = (proc.stderr or "")[-1200:]
        raise StageError(f"command failed ({desc or cmd[0]}):\n{tail}")


def ffmpeg(args: list[str], *, desc: str = "", log_file: Path | None = None) -> None:
    run([_tool("ffmpeg"), "-y", "-hide_banner", "-v", "error", *args],
        desc=desc, log_file=log_file)


def ffprobe(args: list[str]) -> str:
    proc = subprocess.run([_tool("ffprobe"), "-v", "error", *args],
                          capture_output=True, text=True, errors="ignore")
    return proc.stdout.strip()


def duration(path: str | Path) -> float:
    out = ffprobe(["-show_entries", "format=duration",
                   "-of", "default=nk=1:nw=1", str(path)])
    if not out:
        raise StageError(f"cannot read duration of {path}")
    return float(out)


def video_size(path: str | Path) -> tuple[int, int]:
    out = ffprobe(["-select_streams", "v:0", "-show_entries", "stream=width,height",
                   "-of", "csv=p=0:s=x", str(path)])
    w, h = out.split("x")[:2]
    return int(w), int(h)


def has_audio(path: str | Path) -> bool:
    return bool(ffprobe(["-select_streams", "a", "-show_entries", "stream=codec_type",
                         "-of", "csv=p=0", str(path)]))


def mean_volume(path: str | Path, filt: str, start: float = 2.0, dur: float = 2.0) -> float:
    """Mean volume of a filtered band, in dB. Used for audio sanity checks only.

    Do not trust this to judge perceived noise: the >7 kHz band also contains
    sibilants, so a 'noisier' number can mean clearer speech.
    """
    proc = subprocess.run(
        [_tool("ffmpeg"), "-hide_banner", "-ss", str(start), "-t", str(dur),
         "-i", str(path), "-af", f"{filt},volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, errors="ignore")
    for line in proc.stderr.splitlines():
        if "mean_volume:" in line:
            return float(line.split("mean_volume:")[1].replace("dB", "").strip())
    return 0.0


# ----------------------------------------------------------------------- encode
def encode_args(cfg) -> list[str]:
    """Video encoder flags, with a CPU fallback when NVENC is unavailable."""
    enc = cfg["encode"]
    if _nvenc_ok():
        return ["-c:v", enc["codec"], "-preset", enc["nvenc_preset"],
                "-rc", "constqp", "-qp", str(enc["qp"])]
    log("NVENC unavailable, falling back to CPU encoding", indent=1)
    return ["-c:v", enc["fallback_codec"], "-preset", enc["fallback_preset"],
            "-crf", str(enc["fallback_crf"])]


_NVENC: bool | None = None


def _nvenc_ok() -> bool:
    global _NVENC
    if _NVENC is None:
        proc = subprocess.run([_tool("ffmpeg"), "-hide_banner", "-encoders"],
                              capture_output=True, text=True, errors="ignore")
        _NVENC = "h264_nvenc" in proc.stdout
    return _NVENC


# ------------------------------------------------------------------------- json
def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def filter_script(path: Path, graph: str) -> list[str]:
    """Long filter graphs exceed the Windows command-line limit; pass via file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(graph, encoding="utf-8")
    return ["-filter_complex_script", str(path)]
