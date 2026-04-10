# video-generator-prototype001

Offline-first AI video production pipeline. Drop in a `project_spec.json` and get back a narrated, subtitled, talking-head MP4 — entirely on local hardware, no cloud API required.

```
project_spec.json
  → LLM script (Ollama)
  → scene plan + visual prompts (Ollama)
  → background images (SDXL / Pillow slides)
  → voiceover (Piper neural TTS)
  → subtitles (Pillow PNG overlays)
  → lip-synced avatar (SadTalker, transparent PiP)
  → timeline assembly
  → final render (FFmpeg)
```

---

## Features

- **Fully local** — Ollama LLM, Piper TTS, SDXL Turbo on Apple Silicon MPS, SadTalker lip-sync. No cloud account needed.
- **Transparent avatar overlay** — `rembg` removes the presenter's background before SadTalker animates it; FFmpeg chromakey composites the floating face seamlessly above the scene.
- **Correct layer order** — background → avatar → subtitles. Captions always render on top of the avatar, never behind it.
- **Ken Burns motion** — per-scene `zoom_in`, `zoom_out`, `pan_left`, `pan_right` driven by FFmpeg `zoompan`.
- **Contract-first Pydantic schemas** — every stage emits a versioned V1 artifact; stages only depend on schemas, not on each other.
- **Swappable providers** — four ABC interfaces cover LLM, TTS, image/video, and avatar. Swap Ollama → any LLM, Piper → ElevenLabs, SDXL → FLUX via HF Inference, SadTalker → D-ID or Replicate with one flag.
- **Artifact caching** — re-running the pipeline skips any stage whose input hash matches the last run (no redundant LLM calls or TTS renders).
- **No libass required** — subtitles are Pillow-generated RGBA PNGs composited via FFmpeg `overlay`.

---

## Requirements

| Tool | Version | Notes |
|---|---|---|
| Python | ≥ 3.11 | |
| FFmpeg | any modern build | Homebrew default works |
| Ollama | latest | `ollama serve` must be running |
| Piper voice model | en_US-lessac-medium | one-time ~60 MB download |

---

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Install only the extras you need:

```bash
.venv/bin/pip install -e ".[diffusers]"          # local SDXL image generation
.venv/bin/pip install -e ".[pillow_slide]"        # programmatic slide renderer (no GPU)
.venv/bin/pip install -e ".[piper]"               # Piper neural TTS
.venv/bin/pip install -e ".[transparent_avatar]"  # rembg background removal for avatar
.venv/bin/pip install -e ".[image]"               # HuggingFace Inference API
.venv/bin/pip install -e ".[hf_space]"            # HF Space avatar (LatentSync)
.venv/bin/pip install -e ".[elevenlabs]"          # ElevenLabs cloud TTS
.venv/bin/pip install -e ".[replicate]"           # Replicate avatar (SadTalker cloud)
```

### Piper voice model (one-time, ~60 MB)

```bash
mkdir -p ~/.local/share/piper-voices
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx.json
```

---

## Quick Start

### Run an example

```bash
cd examples/demo_explainer
bash run.sh
# Output: artifacts/demo_explainer/render/demo_explainer_draft_avatar.mp4
```

All eight examples follow the same pattern:

| Example | Topic | Image backend |
|---|---|---|
| `demo_explainer` | This pipeline explained | SDXL Turbo |
| `business_ideas/01_spot_the_gap` | Finding market gaps | SDXL Turbo |
| `business_ideas/02_lean_validation` | Lean startup validation | SDXL Turbo |
| `business_ideas/03_problem_first` | Problem-first thinking | SDXL Turbo |
| `business_ideas/04_trend_surfing` | Riding emerging trends | SDXL Turbo |
| `business_ideas/05_jtbd_framework` | Jobs-to-be-done | SDXL Turbo |
| `business_ideas/06_skill_to_startup` | Skill-to-startup path | SDXL Turbo |
| `sample_project` | Sample product launch | Pillow slides |

### Run the full M4 pipeline manually

```bash
# Generate presenter face (one-time per project, ~30s)
.venv/bin/python -m src.main generate-avatar-face examples/demo_explainer/project_spec.json \
  --out-dir artifacts/demo_explainer \
  --diffusers-steps 40

# Full render — SadTalker downloads ~400 MB weights on first run
.venv/bin/python -m src.main run-m4-render examples/demo_explainer/project_spec.json \
  --out-dir artifacts/demo_explainer \
  --image-backend diffusers \
  --diffusers-steps 20 \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx \
  --styled-subtitles \
  --avatar-backend sadtalker-auto \
  --avatar-image artifacts/demo_explainer/avatar_face.png \
  --avatar-pip-position bottom-center \
  --avatar-pip-width 640 \
  --avatar-pip-height 640
```

---

## Pipeline Stages

```
ProjectSpecV1
  → ScriptV1          (LLM: Ollama)
  → ScenePlanV1       (LLM: Ollama)
  → ImagePlanV1       (SDXL / Pillow / HF Inference)
  → AudioPlanV1       (Piper / ElevenLabs / macOS say)
  → SubtitlesV1       (Pillow PNG overlays)
  → TimelineV1        (deterministic assembly)
  → AvatarPlanV1      (SadTalker / D-ID / Replicate / static)
  → rendered MP4      (FFmpeg, 3-pass: scenes → avatar → subtitles)
```

### Avatar compositing (3-pass render)

1. **Base pass** — scene clips + Ken Burns motion + audio, no subtitles yet.
2. **Avatar pass** — if `rembg` is installed, the presenter face is pre-processed (background removed, replaced with #00FF00). SadTalker animates the chromakey face. FFmpeg `chromakey` + `overlay=format=auto` composites the floating head above the background.
3. **Subtitle pass** — Pillow-generated RGBA PNGs overlaid as the topmost layer. Captions always appear above the avatar.

Without `transparent_avatar` installed the pipeline falls back to an opaque PiP rectangle, with subtitles still correctly on top.

---

## Provider Options

### Image backends (`--image-backend`)

| Value | Description |
|---|---|
| `diffusers` | Local SDXL Turbo on Apple Silicon MPS |
| `diffusers-turbo` | Same, fewer steps |
| `pillow_slide` | Programmatic slide renderer (no GPU, instant) |
| `hf_inference` | HuggingFace Inference API |
| `hf_text_to_video` | HF text-to-video models |
| `none` | Black frames |

### TTS backends (`--tts-backend`)

| Value | Description |
|---|---|
| `piper` | Piper neural TTS (local, ~60 MB model) |
| `say` | macOS built-in `say` |
| `kokoro` | Kokoro neural TTS (local) |
| `elevenlabs` | ElevenLabs cloud API |

### Avatar backends (`--avatar-backend`)

| Value | Description |
|---|---|
| `sadtalker-auto` | SadTalker, auto-clones repo + downloads weights (~400 MB) |
| `sadtalker` | SadTalker with manual setup |
| `static` | Loops face image, no lip-sync (instant, for testing) |
| `replicate` | SadTalker via Replicate cloud API |
| `did` | D-ID cloud API |
| `hf_space` | LatentSync via HuggingFace Space |

---

## Project Spec Format

`project_spec.json` is the single entry point:

```json
{
  "spec_version": "v1",
  "project_id": "my_video",
  "brief": "Explain what your video is about...",
  "constraints": {
    "language": "en",
    "tone": "professional-educational",
    "style": "documentary",
    "target_duration_s": 90,
    "aspect_ratio": "16:9",
    "max_scenes": 8
  },
  "output": {
    "resolution": { "width": 1920, "height": 1080 },
    "fps": 30,
    "format": "mp4"
  }
}
```

---

## Architecture

```
src/
  domain/
    schemas.py        # Versioned Pydantic V2 contracts (V1 series)
    models.py         # Internal frozen dataclasses
  pipeline/
    orchestrator.py   # Wires stages, handles caching, retry
    stages/           # One file per stage
    prompt_loader.py
  providers/
    llm/              # OllamaJsonClient
    tts/              # PiperTTSClient, MacOSSayTTSClient, ElevenLabsTTSClient, KokoroTTSClient
    media/            # DiffusersImageClient, PillowSlideClient, HFInferenceImageClient
    avatar/           # SadTalkerAutoClient, StaticAvatarClient, DIDTalkingHeadClient, ...
    stt/
  render/
    ffmpeg_runner.py  # All FFmpeg commands
    subtitle_overlay.py
  storage/
    artifacts.py      # JSON artifact read/write
    run_manifest.py   # Per-run stage hash tracking
prompts/
  script_system.md
  scene_breakdown.md
config/
  models.ollama.yaml
  defaults.yaml
  hardware_profiles.yaml
```

---

## Tests

```bash
.venv/bin/python -m pytest
```

---

## Artifact Validation

```bash
.venv/bin/python -m src.main validate-project-spec <project_spec.json>
.venv/bin/python -m src.main validate-script <script.json>
.venv/bin/python -m src.main validate-scene-plan <scene_plan.json>
.venv/bin/python -m src.main validate-audio-plan <audio_plan.json>
.venv/bin/python -m src.main validate-subtitles <subtitles.json>
.venv/bin/python -m src.main validate-timeline <timeline.json>
```
