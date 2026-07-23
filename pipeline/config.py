"""Config + secrets loading, and the canonical list of pipeline artefacts."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .utils import StageError

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> dict[str, str]:
    """Read .env. Keys never belong in config.yaml (that file gets committed)."""
    env: dict[str, str] = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in env.items():
        os.environ.setdefault(k, v)
    return env


def require_key(env: dict[str, str], name: str) -> str:
    val = env.get(name) or os.environ.get(name, "")
    if not val:
        raise StageError(f"{name} is missing. Add it to {ROOT / '.env'}")
    return val


def load(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.exists():
        raise StageError(f"config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["_root"] = ROOT
    cfg["_work"] = ROOT / cfg["project"]["work_dir"]
    cfg["_work"].mkdir(parents=True, exist_ok=True)
    return cfg


class Paths:
    """Every artefact the pipeline produces, in one place.

    Stages read the outputs of earlier stages through this object, so renaming
    a file never means hunting through modules.
    """

    def __init__(self, cfg: dict):
        w: Path = cfg["_work"]
        self.work = w
        # stage 1
        self.audio16k = w / "source_16k.wav"
        self.words = w / "words_source.json"
        # stage 2
        self.tight_video = w / "tight.mp4"
        self.words_tight = w / "words_tight.json"
        # stage 3
        self.blocks = w / "blocks_en.json"
        # stage 4
        self.tts_dir = w / "tts_blocks"
        self.narration_raw = w / "narration_raw.wav"
        self.narration = w / "narration.wav"
        self.narration_map = w / "narration_map.json"
        self.voice_id = w / "voice_id.txt"
        # stage 5
        self.fitted = w / "fitted.mp4"
        # stage 6
        self.activity = w / "activity.json"
        self.zoom_plan = w / "zoom_plan.json"
        self.zoomed = w / "zoomed.mp4"
        # stage 7
        self.lp_dir = w / "liveportrait"
        self.lp_video = w / "liveportrait" / "avatar_expressive.mp4"
        self.mt_dir = w / "musetalk"
        self.avatar = w / "avatar_synced.mp4"
        # stage 8
        self.badge_mask = w / "_badge_mask.png"
        self.badge_ring = w / "_badge_ring.png"
        self.final = w / "FINAL.mp4"
        # misc
        self.logs = w / "logs"

    def source_video(self, cfg: dict) -> Path:
        src = cfg["source"]["video"]
        if not src:
            raise StageError("source.video is empty in config.yaml")
        p = Path(src)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise StageError(f"source video not found: {p}")
        return p
