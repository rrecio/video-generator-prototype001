# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (requires Python 3.11+)
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Optional extras (install only what you need)
.venv/bin/pip install -e ".[diffusers]"   # local SDXL image generation
.venv/bin/pip install -e ".[image]"       # HuggingFace Inference API
.venv/bin/pip install -e ".[piper]"       # Piper neural TTS
.venv/bin/pip install -e ".[hf_space]"   # HF Space avatar (LatentSync)
.venv/bin/pip install -e ".[elevenlabs]" # ElevenLabs cloud TTS
.venv/bin/pip install -e ".[replicate]"  # Replicate avatar (SadTalker cloud)

# Run tests
.venv/bin/python -m pytest

# Validate artifact files
.venv/bin/python -m src.main validate-project-spec <project_spec.json>
.venv/bin/python -m src.main validate-script <script.json>
.venv/bin/python -m src.main validate-scene-plan <scene_plan.json>
.venv/bin/python -m src.main validate-audio-plan <audio_plan.json>
.venv/bin/python -m src.main validate-subtitles <subtitles.json>
.venv/bin/python -m src.main validate-timeline <timeline.json>

# Pipeline commands (requires Ollama running at localhost:11434)

# M2: project_spec → script → scene_plan
.venv/bin/python -m src.main run-script-scene <project_spec.json>

# M3: + audio + subtitles + timeline
# TTS backends: say (macOS built-in), piper (neural local), kokoro (local), elevenlabs (cloud)
.venv/bin/python -m src.main run-m3-local <project_spec.json> \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx

# M4: + scene images + draft render (requires FFmpeg)
# Image backends: none, pillow_slide, diffusers, diffusers-turbo, hf_inference, hf_text_to_video
.venv/bin/python -m src.main run-m4-render <project_spec.json> \
  --image-backend diffusers \
  --diffusers-steps 20 \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx \
  --styled-subtitles

# M4 with talking-head avatar (SadTalker, auto-setup, runs on Apple Silicon MPS)
# First-time: downloads ~2.7 GB of SadTalker weights automatically
.venv/bin/python -m src.main generate-avatar-face <project_spec.json> \
  --out-dir artifacts/<project_id> \
  --diffusers-steps 40

.venv/bin/python -m src.main run-m4-render <project_spec.json> \
  --out-dir artifacts/<project_id> \
  --image-backend diffusers --diffusers-steps 20 \
  --tts-backend piper \
  --piper-model-path ~/.local/share/piper-voices/en_US-lessac-medium.onnx \
  --styled-subtitles \
  --avatar-backend sadtalker-auto \
  --avatar-image artifacts/<project_id>/avatar_face.png \
  --avatar-pip-position bottom-right
```

### Piper voice model setup (one-time, ~60 MB)

```bash
mkdir -p ~/.local/share/piper-voices
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx
curl -L "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
     -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx.json
```

## Architecture

This is an **offline-first, staged video production pipeline** driven by a single `project_spec.json`. Each stage emits a versioned Pydantic artifact (all V1 contracts) that the next stage consumes.

### Data flow

```
ProjectSpecV1
  → ScriptV1          (LLM: script_stage)
  → ScenePlanV1       (LLM: scene_stage)
  → ImagePlanV1       (image/video: image_stage via MediaAssetClient)
  → AudioPlanV1       (TTS: audio_stage via TTSClient)
  → SubtitlesV1       (subtitle_stage — drawtext via Pillow PNG overlays)
  → TimelineV1        (deterministic: timeline_stage)
  → AvatarPlanV1      (optional: avatar_stage via AvatarClient)
  → rendered video    (FFmpeg: render_stage)
```

### Key design patterns

**Contract-first Pydantic schemas** (`src/domain/schemas.py`) — All inter-stage contracts are versioned Pydantic V2 models with `extra="forbid"`. The pipeline is swappable because stages only depend on these schemas, not on each other.

**Provider abstraction** (`src/providers/`) — Four ABC interfaces define the extension points:
- `LLMJsonClient.generate_json()` — `OllamaJsonClient`
- `TTSClient.synthesize()` — `PiperTTSClient`, `MacOSSayTTSClient`, `ElevenLabsTTSClient`, `KokoroTTSClient`
- `MediaAssetClient.generate_image/video_clip()` — `DiffusersImageClient`, `PillowSlideClient`, `HFInferenceImageClient`, `HFTextToVideoClient`
- `AvatarClient.generate_talking_head()` — `SadTalkerAutoClient`, `StaticAvatarClient`, `DIDTalkingHeadClient`, `ReplicateTalkingHeadClient`, `LatentSyncHFClient`

Adding a new provider means implementing one ABC; no pipeline changes needed.

**`PipelineOrchestrator`** (`src/pipeline/orchestrator.py`) — Wires stages together, handles per-stage caching (replay without re-running expensive LLM calls), and wraps LLM stages in `_with_retry()`.

**Artifact caching** — `ArtifactStore` + `RunManifestStore` (`src/storage/`) persist each stage's JSON output to `artifacts/latest/`. Re-running the orchestrator will skip a stage if the input hash matches the manifest and the artifact file exists.

**Prompt templates** (`prompts/`) — Markdown files loaded at runtime by `prompt_loader.py`. System prompts for `script_stage` and `scene_stage` are passed in at orchestrator construction, not hardcoded.

**Scene visual coherence** — `image_stage.py` builds SD-quality prompts from `background_prompt + narration hint + quality tags`, truncated to fit SDXL's 77-token CLIP limit. Scene titles are composited onto images using Pillow.

**Ken Burns motion** — `ShotSpecV1.motion_style` (`zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `static`) drives FFmpeg `zoompan` filter per scene clip. Auto-assigned from `shot_type` when the LLM omits it.

### Configuration

- `config/models.ollama.yaml` — maps stage names to Ollama model IDs
- `config/defaults.yaml` — output resolution/FPS/format and pipeline concurrency limits
- `config/hardware_profiles.yaml` — tuning knobs keyed by RAM tier (`16gb`, `32gb`, `64gb`)

### Subtitle rendering (no libass required)

Subtitles are rendered as per-cue transparent RGBA PNGs (Pillow) then composited via FFmpeg `overlay` filter. This works with any FFmpeg build, including the default Homebrew install which lacks libass. The ASS/SRT file is still written for archival and player use.

### Avatar pipeline

`AvatarStage` generates one lip-synced video clip per utterance from a face image + audio WAV. Clips are cached on disk. `composite_avatar_clips` in `ffmpeg_runner.py` chains them as a picture-in-picture using FFmpeg `filter_complex`. `SadTalkerAutoClient` auto-clones the SadTalker repo and downloads weights on first use.

### `src/domain/models.py` vs `src/domain/schemas.py`

`models.py` contains plain frozen dataclasses (internal domain objects). `schemas.py` contains the Pydantic V1-versioned contracts used for serialisation and validation across stage boundaries. Prefer `schemas.py` types when crossing stage boundaries.
