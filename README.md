Offline-first AI video production template (Ollama + local tools)

This repo is a boilerplate for generating complete video productions from a single project brief:
- master script (structured JSON)
- scene plan (structured JSON)
- voiceover audio (local TTS)
- subtitles (local STT timing)
- timeline manifest
- final render (FFmpeg)

The codebase is designed around versioned, contract-first Pydantic models so stages are swappable and testable.

Key outputs per run:
- `project_spec.json`
- `script.json`
- `scene_plan.json`
- `audio_plan.json`
- `subtitles.json`
- `timeline.json`
- `run_manifest.json`

Quick commands:
- M2 (`project_spec -> script -> scene_plan`): `.venv/bin/python -m src.main run-script-scene <project_spec.json>`
- M3 (`+ audio + subtitles + timeline`): `.venv/bin/python -m src.main run-m3-local <project_spec.json>`
- M4 (`+ draft render`): `.venv/bin/python -m src.main run-m4-render <project_spec.json>`

