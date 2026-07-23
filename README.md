# Video localisation pipeline

Turns a screencast in one language into a tightened, narrated video in another,
optionally with a talking avatar in the corner.

Source 18:36 (Ukrainian) → 14:43 English narration, or a 2-minute excerpt → 73 s
finished clip with camera moves and an avatar.

---

## What it does

| Stage | Name | Result |
|-------|------|--------|
| 1 | transcribe | speech → text with **word-level** timestamps |
| 2 | cut_pauses | removes dead air, remaps every timing |
| 3 | translate | groups into semantic blocks, translates |
| 4 | tts | ElevenLabs narration + background-noise removal |
| 5 | fit_video | time-scales the **video onto the narration** |
| 6 | zooms | finds where the action is, moves the camera there |
| 7 | avatar | expressions (LivePortrait) + mouth (MuseTalk) |
| 8 | compose | circular badge overlay, final render |

Stages 1–6 and 8 run in this environment. Stage 7 is optional and drives two
external tools.

---

## Install

```bash
conda create -n videopipe python=3.10 -y
conda activate videopipe
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```

Create `.env` in the project root:

```
ELEVENLABS_API_KEY=your_key
ANTHROPIC_API_KEY=your_key      # optional, stage 3
```

`.env` is gitignored. Keys never go in `config.yaml`.

**ElevenLabs notes.** The API key needs the *Text to Speech*, *Voices → Read* and
*Models → Read* permissions, otherwise every call returns 401. Voices from the
Voice Library require a paid plan; built-in voices work on free.

---

## Run

```bash
python run.py --list              # what each stage does
python run.py                     # everything
python run.py --stages 4,5,6      # just these
python run.py --from 5            # stage 5 onwards
python run.py --source clip.mp4   # override the configured source
```

Set at minimum in `config.yaml`:

```yaml
source:
  video: "path/to/screencast.mp4"
  language: uk

tts:
  voice_id: "your_elevenlabs_voice_id"
```

Everything lands in `work/`, final file is `work/FINAL.mp4`.

---

## Avatar setup (stage 7, optional)

Needs two repositories in separate conda environments — their dependencies
conflict, so they cannot share one.

```bash
# LivePortrait - facial expressions
git clone https://github.com/KwaiVGI/LivePortrait.git
conda create -n liveportrait python=3.10 -y
# torch 2.0.1+cu118, then requirements_base.txt
# weights: huggingface.co/KwaiVGI/LivePortrait -> pretrained_weights/

# MuseTalk - mouth synchronisation
git clone https://github.com/TMElyralab/MuseTalk.git
conda create -n musetalk python=3.10 -y
# torch 2.0.1+cu118, requirements.txt (tensorflow is not needed for inference)
# mmpose needs: mim install mmengine mmcv==2.0.1
#               pip install --no-deps mmdet==3.1.0 mmpose==1.1.0
#   (--no-deps skips chumpy, which no longer builds and is only used for
#    body models, not faces)
# weights: models/musetalkV15, sd-vae, whisper, dwpose, face-parse-bisent
```

Point `config.yaml` at both environments, then:

```yaml
avatar:
  enabled: true
  photo: "assets/portrait.png"       # front-facing, level head, even light
  driving_video: "assets/perf.mov"   # you, performing the expressions
```

### Recording the driving video

Play the generated narration in **headphones** and mouth along with it. Face the
camera, keep the head level, ~73 s. Only the motion is used — appearance,
lighting and makeup are irrelevant, and the audio is discarded.

Perfect lip timing is not required: MuseTalk re-draws the mouth from the audio
afterwards. The recording only supplies expressions.

---

## Things that cost time to learn

**Batch sizes on 8 GB cards.** Defaults spill into system RAM and slow down
roughly 78×, while showing 100 % GPU usage. MuseTalk `batch_size: 4`, and small
batches for anything else. Symptom: GPU pinned at 100 %, VRAM near the limit,
progress counter barely moving.

**Never stretch audio to fit video.** Squeezing translated phrases into the
original speaker's timing causes rushing and gaps. Generate the narration at its
natural pace and scale the video instead (stage 5).

**Word boundaries carry ~50–150 ms of error.** Cutting closer than `pad_after` /
`pad_before` clips consonants audibly.

**Still images in filter graphs need `-loop 1`.** Otherwise the graph ends after
one frame and the overlay silently freezes.

**Do not judge audio by spectrum metrics.** The >7 kHz band contains sibilants,
so "more high-frequency energy" can mean clearer speech. `loudnorm` in
particular raised the noise floor by ~9 dB while appearing to improve the
numbers. Audio Isolation fixed what filters could not — verified by listening.

**ffmpeg 4.x compatibility.** `h264_nvenc` rejects `p1`–`p7` presets (use `hq`),
and `amix` has no `normalize` option. `encode_args()` falls back to libx264 when
NVENC is missing.

**Windows specifics.** `PYTHONUTF8=1` or Cyrillic output crashes the console;
`KMP_DUPLICATE_LIB_OK=TRUE` or faster-whisper aborts on Anaconda's duplicate
OpenMP runtime. Both are set in `pipeline/utils.py`.

---

## Cost and timing

Measured on an 18.6-minute source (9 196 characters of English narration),
RTX 3070 Laptop 8 GB, 16 CPU cores:

| Item | Cost | Time |
|------|------|------|
| Transcription (local) | free | 15–20 min |
| Narration (ElevenLabs) | ~9 200 credits | 3–5 min |
| Pause cutting, fitting, zooms | free | ~5 min |
| Avatar (both passes) | free | ~20 min |

ElevenLabs Starter (30 000 credits, $5/mo) covers roughly three such videos per
month. Audio Isolation is billed separately from synthesis.

---

## Layout

```
config.yaml          all tunables
run.py               CLI
pipeline/
  config.py          config + .env + artefact paths
  utils.py           ffmpeg wrappers, probing, logging
  s1..s8_*.py        one module per stage
work/                everything generated (gitignored)
```

Each stage reads the previous stage's output through `Paths`, so a stage can be
re-run alone after editing `config.yaml` — useful for iterating on
`avatar.musetalk.bbox_shift` (negative values reduce mouth opening) or on
`badge.diameter` without redoing the narration.
