# Video Generator

Turn a written brief into a fully produced, narrated video — on your own computer, no subscriptions required.

Write a short description of what you want the video to cover. The pipeline does the rest: writes the script, generates visuals, records the voiceover, adds subtitles, and places a lip-synced presenter on screen.

**What you get:**

![Pipeline overview](https://via.placeholder.com/800x120/1a1a2e/ffffff?text=Brief+→+Script+→+Visuals+→+Narration+→+Subtitles+→+Presenter+→+MP4)

- A professionally structured script, written by an AI from your brief
- One cinematic background image per scene
- Studio-quality narration (neural text-to-speech)
- Styled subtitles, always readable, always on top
- A lip-synced talking-head presenter floating above the scene
- Final MP4, ready to share

Everything runs locally. No cloud API, no per-minute billing, no data leaving your machine.

---

## Who is this for?

| You want to… | This handles it |
|---|---|
| Produce explainer videos without a video team | ✅ |
| Prototype video content before investing in production | ✅ |
| Generate consistent branded videos at scale | ✅ |
| Keep your content and scripts on-premises | ✅ |
| Control every aspect of the pipeline | ✅ |

---

## Before you start

You need four things installed on your Mac:

| What | Why | How |
|---|---|---|
| **Python 3.11+** | Runs the pipeline | `brew install python` |
| **FFmpeg** | Assembles the final video | `brew install ffmpeg` |
| **Ollama** | Writes the script locally | [ollama.com/download](https://ollama.com/download) |
| **A Piper voice model** | Neural narration (~60 MB, one-time) | See step below |

**Download the voice model (one-time):**

```bash
mkdir -p ~/.local/share/piper-voices
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx.json
```

---

## Setup (one time, ~2 minutes)

```bash
# 1. Clone this repo
git clone https://github.com/rrecio/video-generator-prototype001
cd video-generator-prototype001

# 2. Create a Python environment and install the pipeline
python -m venv .venv
.venv/bin/pip install -e ".[diffusers,piper,transparent_avatar]"

# 3. Start Ollama (keep this running in a separate terminal)
ollama serve

# 4. Pull the script-writing model
ollama pull gemma3
```

> **Apple Silicon note:** image generation and lip-sync run on your GPU automatically via Metal (MPS). No CUDA required.

---

## Make your first video (5 minutes)

Eight ready-to-run examples are included. Each one runs the full pipeline end-to-end:

```bash
cd examples/demo_explainer
bash run.sh
```

Your video will appear at:
```
artifacts/demo_explainer/render/demo_explainer_draft_avatar.mp4
```

**All included examples:**

| Example | What it covers |
|---|---|
| `demo_explainer` | How this pipeline works — a video about the tool itself |
| `business_ideas/01_spot_the_gap` | How to find underserved market opportunities |
| `business_ideas/02_lean_validation` | Validating ideas before building |
| `business_ideas/03_problem_first` | Leading with the customer problem |
| `business_ideas/04_trend_surfing` | Identifying and riding emerging trends |
| `business_ideas/05_jtbd_framework` | Jobs-to-be-done framework explained |
| `business_ideas/06_skill_to_startup` | Turning expertise into a business |
| `sample_project` | A sample product launch video |

---

## Make your own video

Create a `project_spec.json` file anywhere. This is your brief:

```json
{
  "spec_version": "v1",
  "project_id": "my_video",
  "brief": "Produce a 90-second explainer for potential investors about our SaaS platform that automates expense reporting for mid-size companies. Cover the problem, our solution, key differentiators, and a call to action. Tone: confident and data-driven.",
  "constraints": {
    "language": "en",
    "tone": "professional",
    "style": "documentary",
    "target_duration_s": 90,
    "max_scenes": 8
  },
  "output": {
    "resolution": { "width": 1920, "height": 1080 },
    "fps": 30,
    "format": "mp4"
  }
}
```

Then run:

```bash
# Generate the presenter face (one-time per project, ~30 seconds)
.venv/bin/python -m src.main generate-avatar-face my_video/project_spec.json \
  --out-dir artifacts/my_video \
  --diffusers-steps 40

# Run the full pipeline
.venv/bin/python -m src.main run-m4-render my_video/project_spec.json \
  --out-dir artifacts/my_video \
  --image-backend diffusers \
  --diffusers-steps 20 \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx \
  --styled-subtitles \
  --avatar-backend sadtalker-auto \
  --avatar-image artifacts/my_video/avatar_face.png \
  --avatar-pip-position bottom-center \
  --avatar-pip-width 640 \
  --avatar-pip-height 640
```

> **First run only:** the presenter model (SadTalker) downloads ~400 MB of weights automatically. Subsequent runs start instantly from cache.

---

## Customisation options

### Video style

| Option | What it changes |
|---|---|
| `--image-backend diffusers` | AI-generated cinematic backgrounds (requires GPU, ~20s/scene) |
| `--image-backend pillow_slide` | Clean graphic slides — faster, no GPU needed |
| `--diffusers-steps 20` | More steps = higher image quality, slower |

### Voice

| Option | What it changes |
|---|---|
| `--tts-backend piper` | Neural voice, fully local (recommended) |
| `--tts-backend say` | macOS built-in voice, instant |
| `--tts-backend elevenlabs` | ElevenLabs cloud voice (requires API key, billed per character) |

### Presenter

| Option | What it changes |
|---|---|
| `--avatar-backend sadtalker-auto` | Lip-synced talking head, fully local (recommended) |
| `--avatar-backend static` | Still image PiP — no lip-sync, instant, good for testing |
| `--avatar-backend replicate` | SadTalker via Replicate cloud (requires API key) |
| `--avatar-pip-position` | `bottom-left`, `bottom-center`, `bottom-right`, `top-*` |
| `--avatar-pip-width / --height` | Presenter window size in pixels |

### Tone and style (in `project_spec.json`)

| `tone` | Effect |
|---|---|
| `professional-educational` | Clear, structured, authoritative |
| `conversational` | Friendly and approachable |
| `documentary` | Narrative, immersive |
| `motivational` | Energetic, action-oriented |

---

## Re-running without starting over

The pipeline caches each stage. If you re-run after changing only the brief, it regenerates the script and everything downstream — but skips any stage whose inputs haven't changed (audio files, existing images, etc.).

This means you can iterate on the brief quickly without waiting for the full pipeline each time.

---

## Pipeline stages (for reference)

If you want to run stages individually or inspect intermediate results:

```bash
# Stage M2: brief → script → scene plan only
.venv/bin/python -m src.main run-script-scene project_spec.json

# Stage M3: + audio + subtitles + timeline (no video render)
.venv/bin/python -m src.main run-m3-local project_spec.json \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx

# Stage M4: full render (images + avatar + final video)
.venv/bin/python -m src.main run-m4-render project_spec.json ...
```

All intermediate files are saved in your `--out-dir` as readable JSON:

| File | Contains |
|---|---|
| `script.json` | Full narration script, scene by scene |
| `scene_plan.json` | Visual intent and shot specs per scene |
| `audio_plan.json` | Audio file paths and timing |
| `subtitles.json` | Subtitle cues with start/end times |
| `timeline.json` | Final scene durations and layout |

---

## Troubleshooting

**Ollama is not running**
```bash
ollama serve   # keep this terminal open
```

**SadTalker download is slow**
The first run downloads ~400 MB of model weights. This happens once. Subsequent runs use the local cache at `~/.local/share/sadtalker/`.

**Out of memory during image generation**
Reduce `--diffusers-steps` to `10` or switch to `--image-backend pillow_slide` (no GPU needed).

**Video has no avatar**
Make sure you ran `generate-avatar-face` first and pass `--avatar-image` pointing to the generated PNG.

---

## For developers

Full architecture, provider interfaces, schema contracts, and test instructions are documented in [`CLAUDE.md`](./CLAUDE.md).

Run tests:
```bash
.venv/bin/python -m pytest
```
