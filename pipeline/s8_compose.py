"""Stage 8 - place the avatar as a circular badge over the finished video.

The mask and ring are still images. They MUST be fed with -loop 1: a single
frame input ends the filter chain after one frame, which silently freezes the
avatar on its first frame while the rest of the video keeps playing.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from .config import Paths
from .utils import (StageError, duration, encode_args, ffmpeg, log, step,
                    video_size)

_ANCHORS = {
    "bottom-right": ("W-w-{m}", "H-h-{m}"),
    "bottom-left":  ("{m}",     "H-h-{m}"),
    "top-right":    ("W-w-{m}", "{m}"),
    "top-left":     ("{m}",     "{m}"),
}


def run(cfg: dict) -> None:
    step("STAGE 8 - compose final video")
    p = Paths(cfg)
    if not p.zoomed.exists():
        raise StageError("stage 6 output missing - run stage 6 first")

    if not cfg["avatar"]["enabled"] or not p.avatar.exists():
        log("no avatar - publishing the zoomed video as final", indent=1)
        ffmpeg(["-i", str(p.zoomed), "-c", "copy", str(p.final)])
        log(f"-> {p.final.name} ({duration(p.final):.2f}s)", indent=1)
        return

    b = cfg["badge"]
    diameter, ring, margin = b["diameter"], b["ring"], b["margin"]
    _make_masks(p, diameter, ring, b.get("ring_color", "#FFFFFF"))

    aw, ah = video_size(p.avatar)
    side = min(aw, ah)
    # Centre the crop on the face: it sits in the upper part of a portrait frame.
    yoff = max(0, min(int(0.42 * ah - side / 2), ah - side))
    xoff = max(0, (aw - side) // 2)
    log(f"avatar {aw}x{ah} -> square crop {side} at ({xoff},{yoff})", indent=1)

    anchor = _ANCHORS.get(b["position"], _ANCHORS["bottom-right"])
    x_expr, y_expr = anchor[0].format(m=margin), anchor[1].format(m=margin)

    graph = (
        f"[1:v]crop={side}:{side}:{xoff}:{yoff},scale={diameter}:{diameter},format=rgba[av];"
        f"[av][3:v]alphamerge[circle];"
        f"[2:v][circle]overlay=(W-w)/2:(H-h)/2[badge];"
        f"[0:v][badge]overlay={x_expr}:{y_expr}[v]"
    )

    ffmpeg(["-i", str(p.zoomed),
            "-i", str(p.avatar),
            "-loop", "1", "-i", str(p.badge_ring),
            "-loop", "1", "-i", str(p.badge_mask),
            "-filter_complex", graph,
            "-map", "[v]", "-map", "0:a",
            *encode_args(cfg),
            "-c:a", "aac", "-b:a", cfg["encode"]["audio_bitrate"],
            "-shortest", str(p.final)],
           desc=f"overlaying {diameter}px badge ({b['position']})",
           log_file=p.logs / "compose.log")

    log(f"-> {p.final} ({duration(p.final):.2f}s)", indent=1)


def _make_masks(p: Paths, diameter: int, ring: int, colour: str) -> None:
    """Alpha mask for the avatar, plus a filled disc that shows as the ring."""
    ss = 4  # supersample, then downscale for clean edges
    mask = Image.new("L", (diameter * ss, diameter * ss), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, diameter * ss - 1, diameter * ss - 1], fill=255)
    mask.resize((diameter, diameter), Image.LANCZOS).save(p.badge_mask)

    outer = diameter + 2 * ring
    disc = Image.new("RGBA", (outer * ss, outer * ss), (0, 0, 0, 0))
    ImageDraw.Draw(disc).ellipse([0, 0, outer * ss - 1, outer * ss - 1],
                                 fill=_rgba(colour))
    disc.resize((outer, outer), Image.LANCZOS).save(p.badge_ring)


def _rgba(colour: str) -> tuple[int, int, int, int]:
    c = colour.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), 255)
