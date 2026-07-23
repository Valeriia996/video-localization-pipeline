#!/usr/bin/env python
"""Video pipeline runner.

    python run.py                      # all stages
    python run.py --stages 4,5,6       # only these
    python run.py --from 5             # stage 5 to the end
    python run.py --list               # what each stage does
    python run.py --source clip.mp4    # override config
"""
from __future__ import annotations

import argparse
import sys
import traceback

from pipeline import config
from pipeline.utils import StageError, log, step

STAGES = [
    ("1", "transcribe",  "speech to text with word timestamps"),
    ("2", "cut_pauses",  "remove dead air, remap the timeline"),
    ("3", "translate",   "group into semantic blocks, translate"),
    ("4", "tts",         "synthesise narration, isolate voice"),
    ("5", "fit_video",   "time-scale video onto the narration"),
    ("6", "zooms",       "activity analysis, camera moves"),
    ("7", "avatar",      "expressions (LivePortrait) + mouth (MuseTalk)"),
    ("8", "compose",     "circular badge, final render"),
]

_MODULES = {
    "1": "s1_transcribe", "2": "s2_cut_pauses", "3": "s3_translate",
    "4": "s4_tts", "5": "s5_fit_video", "6": "s6_zooms",
    "7": "s7_avatar", "8": "s8_compose",
}


def parse_selection(args) -> list[str]:
    ids = [s[0] for s in STAGES]
    if args.stages:
        chosen = [s.strip() for s in args.stages.split(",") if s.strip()]
        unknown = [c for c in chosen if c not in ids]
        if unknown:
            sys.exit(f"unknown stage(s): {', '.join(unknown)}")
        return chosen
    if args.from_stage:
        if args.from_stage not in ids:
            sys.exit(f"unknown stage: {args.from_stage}")
        return ids[ids.index(args.from_stage):]
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to config.yaml")
    ap.add_argument("--stages", help="comma-separated stage ids, e.g. 4,5,6")
    ap.add_argument("--from", dest="from_stage", help="run from this stage onwards")
    ap.add_argument("--source", help="override source.video")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    args = ap.parse_args()

    if args.list:
        print("\nStages:")
        for sid, name, desc in STAGES:
            print(f"  {sid}  {name:<12} {desc}")
        print()
        return 0

    try:
        cfg = config.load(args.config)
    except StageError as exc:
        sys.exit(str(exc))

    if args.source:
        cfg["source"]["video"] = args.source

    selection = parse_selection(args)
    names = ", ".join(dict((s[0], s[1]) for s in STAGES)[s] for s in selection)
    step(f"PIPELINE: {names}")
    log(f"work dir: {cfg['_work']}")

    import importlib
    for sid in selection:
        module = importlib.import_module(f"pipeline.{_MODULES[sid]}")
        try:
            module.run(cfg)
        except StageError as exc:
            log("")
            log(f"STAGE {sid} FAILED: {exc}")
            return 1
        except Exception:                     # noqa: BLE001 - surface the trace
            log("")
            log(f"STAGE {sid} CRASHED:")
            traceback.print_exc()
            return 1

    step("DONE")
    final = cfg["_work"] / "FINAL.mp4"
    if final.exists():
        log(f"result: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
