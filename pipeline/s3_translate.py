"""Stage 3 - turn the tightened transcript into semantic blocks in the target language.

Blocks, not sentences-per-segment. The recogniser splits speech into ~3 second
chunks; feeding those to a voice produces choppy delivery. Grouping them into
whole thoughts lets the voice place its own intonation and breathing.

Each block keeps the source time range it came from, so stage 5 knows which part
of the video belongs to which phrase.

If ANTHROPIC_API_KEY is set the translation is done by the model; otherwise an
existing blocks file is reused, which lets you hand-edit the script and re-run.
"""
from __future__ import annotations

import json

from .config import Paths, load_env
from .utils import StageError, log, read_json, step, write_json

_SYSTEM = """You translate a screencast narration into natural spoken {target}.

Rules:
- Group the transcript into 6-12 semantic blocks, one complete thought each.
- Write how a person speaks on camera, not how documentation reads.
- Keep every product/UI name exactly as given in the glossary.
- Do not invent facts. Do not add marketing language.
- Drop filler and false starts; keep the meaning.

Return ONLY valid JSON:
{{"blocks":[{{"id":0,"src_start":0.0,"src_end":8.9,"text":"..."}}]}}
src_start/src_end must cover the source timeline contiguously, no gaps."""


def run(cfg: dict) -> None:
    step("STAGE 3 - translate into semantic blocks")
    p = Paths(cfg)
    if not p.words_tight.exists():
        raise StageError("stage 2 output missing - run stage 2 first")

    tight = read_json(p.words_tight)
    tr = cfg["translate"]

    lines = []
    for seg in tight["segments"]:
        text = seg["text"]
        for wrong, right in (tr.get("fixups") or {}).items():
            text = text.replace(wrong, right)
        lines.append(f"[{seg['start']:.2f}-{seg['end']:.2f}] {text}")
    transcript = "\n".join(lines)

    env = load_env()
    api_key = env.get("ANTHROPIC_API_KEY")

    if not api_key:
        if p.blocks.exists():
            blocks = read_json(p.blocks)
            log("ANTHROPIC_API_KEY not set - reusing existing blocks file", indent=1)
            log(f"{len(blocks['blocks'])} blocks (edit {p.blocks.name} to change wording)",
                indent=1)
            return
        raise StageError(
            "No ANTHROPIC_API_KEY and no existing blocks file.\n"
            f"Either add the key to .env, or write {p.blocks} by hand as:\n"
            '{"blocks":[{"id":0,"src_start":0.0,"src_end":8.9,"text":"..."}]}')

    blocks = _translate_with_llm(api_key, cfg, transcript, tight["duration"])
    write_json(p.blocks, {
        "target_language": tr["target_language"],
        "source_duration": tight["duration"],
        "blocks": blocks,
    })
    total_chars = sum(len(b["text"]) for b in blocks)
    log(f"{len(blocks)} blocks, {total_chars} characters", indent=1)
    log(f"-> {p.blocks.name}", indent=1)


def _translate_with_llm(api_key: str, cfg: dict, transcript: str, dur: float) -> list[dict]:
    try:
        import anthropic
    except ImportError as exc:
        raise StageError("pip install anthropic (or clear ANTHROPIC_API_KEY "
                         "to hand-write the blocks file)") from exc

    tr = cfg["translate"]
    glossary = "\n".join(f"  {v}" for v in (tr.get("fixups") or {}).values()) or "  (none)"

    client = anthropic.Anthropic(api_key=api_key)
    log(f"asking {tr['llm_model']} to build the blocks", indent=1)
    msg = client.messages.create(
        model=tr["llm_model"],
        max_tokens=4000,
        system=_SYSTEM.format(target=tr["target_language"]),
        messages=[{"role": "user", "content":
                   f"Glossary (use verbatim):\n{glossary}\n\n"
                   f"Total duration: {dur:.2f}s\n\nTranscript:\n{transcript}"}],
    )

    raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].removeprefix("json").strip()
    try:
        blocks = json.loads(raw)["blocks"]
    except Exception as exc:
        raise StageError(f"model returned unparseable JSON:\n{raw[:500]}") from exc

    for i, b in enumerate(blocks):
        b["id"] = i
        b["src_start"] = float(b["src_start"])
        b["src_end"] = float(b["src_end"])
    return blocks
