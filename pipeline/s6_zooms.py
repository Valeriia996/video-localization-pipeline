"""Stage 6 - camera moves driven by where the action actually is.

A screencast changes in small regions: a cursor, a menu opening, a field being
typed. Diffing sampled frames locates that region, and the camera is pointed at
it. Two rules fall out of the measurements:

  * wide, busy change  -> stay wide (a page-level event; cropping hides context)
  * small, concentrated change -> zoom in (this is where unreadable detail lives)

Zoom is capped at source_width / out_width, so the image is never upscaled.
"""
from __future__ import annotations

import glob
import shutil

import numpy as np
from PIL import Image

from .config import Paths
from .utils import (StageError, duration, encode_args, ffmpeg, filter_script,
                    log, read_json, step, video_size, write_json)


def run(cfg: dict) -> None:
    step("STAGE 6 - analyse activity and render zooms")
    p = Paths(cfg)
    if not p.fitted.exists():
        raise StageError("stage 5 output missing - run stage 5 first")

    if not cfg["zooms"]["enabled"]:
        log("zooms disabled in config - copying fitted video through", indent=1)
        shutil.copy2(p.fitted, p.zoomed)
        return

    _analyse(cfg, p)
    _plan(cfg, p)
    _render(cfg, p)


# ------------------------------------------------------------------ analyse
def _analyse(cfg: dict, p: Paths) -> None:
    z = cfg["zooms"]
    w, h = video_size(p.fitted)
    dur = duration(p.fitted)
    small_h = int(z["analysis_width"] * h / w)

    tmp = p.work / "_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    ffmpeg(["-i", str(p.fitted),
            "-vf", f"fps={z['analysis_fps']},scale={z['analysis_width']}:{small_h}",
            str(tmp / "f%05d.png")],
           desc=f"sampling frames at {z['analysis_fps']} fps")

    files = sorted(glob.glob(str(tmp / "f*.png")))
    frames = [np.asarray(Image.open(f).convert("L"), dtype=np.float32) for f in files]
    diffs = [np.abs(b - a) for a, b in zip(frames, frames[1:])]
    shutil.rmtree(tmp, ignore_errors=True)

    per_win = max(1, int(z["window"] * z["analysis_fps"]))
    windows = []
    for i in range(0, len(diffs), per_win):
        chunk = diffs[i:i + per_win]
        if not chunk:
            continue
        acc = np.max(np.stack(chunk), axis=0)
        t0, t1 = i / z["analysis_fps"], min(dur, (i + len(chunk)) / z["analysis_fps"])

        mask = acc >= max(8.0, float(np.percentile(acc, 99.0)))
        if mask.sum() < 12:
            windows.append({"start": round(t0, 2), "end": round(t1, 2),
                            "activity": 0.0, "cx": 0.5, "cy": 0.5, "box": None})
            continue

        ys, xs = np.nonzero(mask)
        wgt = acc[ys, xs]
        cx = float((xs * wgt).sum() / wgt.sum()) / acc.shape[1]
        cy = float((ys * wgt).sum() / wgt.sum()) / acc.shape[0]
        x0, x1 = np.percentile(xs, [3, 97]) / acc.shape[1]
        y0, y1 = np.percentile(ys, [3, 97]) / acc.shape[0]
        windows.append({"start": round(t0, 2), "end": round(t1, 2),
                        "activity": round(float(acc.mean()), 2),
                        "cx": round(cx, 4), "cy": round(cy, 4),
                        "box": [round(float(x0), 4), round(float(y0), 4),
                                round(float(x1), 4), round(float(y1), 4)]})

    write_json(p.activity, {"w": w, "h": h, "duration": round(dur, 2),
                            "window": z["window"], "windows": windows})
    log(f"{len(windows)} activity windows", indent=1)


# --------------------------------------------------------------------- plan
def _plan(cfg: dict, p: Paths) -> None:
    z = cfg["zooms"]
    data = read_json(p.activity)
    wins = data["windows"]

    raw = []
    for w in wins:
        box, act = w["box"], w["activity"]
        if not box:
            raw.append((1.0, 0.5, 0.5))
            continue
        bw = max(box[2] - box[0], 1e-3)
        bh = max(box[3] - box[1], 1e-3)
        if act >= 3.0:
            zoom = 1.0 if (bw > 0.45 or bh > 0.45) else min(z["cover"] / max(bw, bh), 1.25)
        else:
            zoom = min(z["cover"] / max(bw, bh, 0.18), z["max_zoom"])
        raw.append((max(1.0, min(z["max_zoom"], zoom)), w["cx"], w["cy"]))

    k = z["smooth"]
    sm = []
    for i in range(len(raw)):
        chunk = raw[max(0, i - k):min(len(raw), i + k + 1)]
        sm.append(tuple(sum(c[j] for c in chunk) / len(chunk) for j in range(3)))

    shots, cur = [], {"start": wins[0]["start"], "end": wins[0]["end"],
                      "z": [sm[0][0]], "cx": [sm[0][1]], "cy": [sm[0][2]]}
    for w, (zz, cx, cy) in zip(wins[1:], sm[1:]):
        stable = (abs(zz - sum(cur["z"]) / len(cur["z"])) < 0.14
                  and abs(cx - sum(cur["cx"]) / len(cur["cx"])) < 0.14
                  and abs(cy - sum(cur["cy"]) / len(cur["cy"])) < 0.14)
        if stable or (cur["end"] - cur["start"]) < z["min_shot"]:
            cur["end"] = w["end"]
            cur["z"].append(zz); cur["cx"].append(cx); cur["cy"].append(cy)
        else:
            shots.append(cur)
            cur = {"start": w["start"], "end": w["end"],
                   "z": [zz], "cx": [cx], "cy": [cy]}
    shots.append(cur)

    if len(shots) > 1 and shots[-1]["end"] - shots[-1]["start"] < z["min_shot"]:
        last = shots.pop()
        shots[-1]["end"] = last["end"]
        for key in ("z", "cx", "cy"):
            shots[-1][key] += last[key]

    out = []
    for s in shots:
        zoom = round(sum(s["z"]) / len(s["z"]), 3)
        cx = sum(s["cx"]) / len(s["cx"])
        cy = sum(s["cy"]) / len(s["cy"])
        half = 0.5 / zoom                       # keep the crop inside the frame
        out.append({"start": round(s["start"], 2), "end": round(s["end"], 2),
                    "zoom": zoom,
                    "cx": round(min(max(cx, half), 1 - half), 4),
                    "cy": round(min(max(cy, half), 1 - half), 4)})

    write_json(p.zoom_plan, {"w": data["w"], "h": data["h"],
                             "duration": data["duration"], "shots": out})

    log(f"{len(out)} shots", indent=1)
    for s in out:
        bar = "#" * int((s["zoom"] - 1) * 20)
        log(f"{s['start']:>5.1f}-{s['end']:<7.1f}{s['zoom']:>6.2f}x  "
            f"({s['cx']:.2f},{s['cy']:.2f}) {bar}", indent=2)


# ------------------------------------------------------------------- render
def _render(cfg: dict, p: Paths) -> None:
    z = cfg["zooms"]
    plan = read_json(p.zoom_plan)
    shots = plan["shots"]
    out_w = z["out_width"]
    out_h = int(round(out_w * plan["h"] / plan["w"] / 2)) * 2
    fps = cfg["fit"]["fps"]
    frames = max(1, int(z["transition"] * fps))

    parts = []
    prev = (shots[0]["zoom"], shots[0]["cx"], shots[0]["cy"])
    for i, s in enumerate(shots):
        z0, cx0, cy0 = prev
        z1, cx1, cy1 = s["zoom"], s["cx"], s["cy"]
        prog = f"min(1,on/{frames})"
        ease = f"({prog}*{prog}*(3-2*{prog}))"          # smoothstep
        zexp = f"{z0:.4f}+({z1:.4f}-{z0:.4f})*{ease}"
        cxex = f"{cx0:.4f}+({cx1:.4f}-{cx0:.4f})*{ease}"
        cyex = f"{cy0:.4f}+({cy1:.4f}-{cy0:.4f})*{ease}"
        parts.append(
            f"[0:v]trim=start={s['start']:.3f}:end={s['end']:.3f},"
            f"setpts=PTS-STARTPTS,fps={fps},"
            f"zoompan=z='{zexp}'"
            f":x='max(0,min(iw-iw/zoom,iw*({cxex})-(iw/zoom)/2))'"
            f":y='max(0,min(ih-ih/zoom,ih*({cyex})-(ih/zoom)/2))'"
            f":d=1:s={out_w}x{out_h}:fps={fps}[v{i}];")
        prev = (z1, cx1, cy1)

    graph = ("".join(parts) + "".join(f"[v{i}]" for i in range(len(shots)))
             + f"concat=n={len(shots)}:v=1:a=0[v]")

    ffmpeg([*["-i", str(p.fitted)],
            *filter_script(p.work / "_zoom_filter.txt", graph),
            "-map", "[v]", "-map", "0:a",
            *encode_args(cfg),
            "-c:a", "aac", "-b:a", cfg["encode"]["audio_bitrate"],
            "-shortest", str(p.zoomed)],
           desc=f"rendering {len(shots)} shots at {out_w}x{out_h}",
           log_file=p.logs / "zooms.log")

    log(f"-> {p.zoomed.name} ({duration(p.zoomed):.2f}s)", indent=1)
