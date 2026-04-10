from __future__ import annotations

from pathlib import Path

from src.domain.schemas import ProjectSpecV1
from src.pipeline.orchestrator import PipelineOrchestrator
from src.providers.llm.base import LLMJsonClient
from src.providers.stt.base import STTClient
from src.providers.tts.base import TTSClient


class StubLLM(LLMJsonClient):
    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, *, model: str, system_prompt: str, user_prompt: str) -> dict:
        self.calls += 1
        if "scene planner" in system_prompt.lower():
            return {
                "scene_plan_version": "v1",
                "project_id": "p1",
                "scenes": [
                    {
                        "scene_index": 0,
                        "visual_intent": "intro",
                        "shots": [
                            {
                                "shot_index": 0,
                                "shot_type": "establishing",
                                "duration_estimate_s": 2.0,
                                "camera_prompt": "wide shot",
                                "background_prompt": "studio",
                            }
                        ],
                        "narration_utterances": [0],
                    }
                ],
            }
        return {
            "script_version": "v1",
            "project_id": "p1",
            "title": "Stub Script",
            "scenes": [
                {
                    "scene_index": 0,
                    "scene_title": "Intro",
                    "visual_description": "studio opening",
                    "dialogue": [
                        {"utterance_index": 0, "speaker": "narrator", "text": "welcome to the offline pipeline"}
                    ],
                }
            ],
        }


class StubTTS(TTSClient):
    def __init__(self) -> None:
        self.calls = 0

    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        self.calls += 1
        _ = text, voice_profile
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        output_wav_path.write_bytes(b"RIFFSTUB")
        return 1.0


class StubSTT(STTClient):
    def __init__(self) -> None:
        self.calls = 0

    def transcribe_text(self, *, audio_wav_path: Path, language: str) -> str:
        self.calls += 1
        _ = language
        return f"stub:{audio_wav_path.stem}"


class StubRenderStage:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.calls = 0

    def run(self, **kwargs) -> Path:  # type: ignore[no-untyped-def]
        _ = kwargs
        self.calls += 1
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(b"FAKE_MP4")
        return self.output_path


def test_e2e_stubbed_pipeline_generates_artifacts_manifest_and_uses_cache(tmp_path: Path) -> None:
    script_prompt = tmp_path / "script.md"
    scene_prompt = tmp_path / "scene.md"
    script_prompt.write_text("You are a script writer.", encoding="utf-8")
    scene_prompt.write_text("You are a scene planner.", encoding="utf-8")

    project = ProjectSpecV1.model_validate(
        {
            "spec_version": "v1",
            "project_id": "p1",
            "brief": "test",
            "constraints": {"language": "en", "tone": "cinematic", "style": "minimal"},
            "output": {"resolution": {"width": 1280, "height": 720}, "fps": 30, "format": "mp4"},
        }
    )
    llm = StubLLM()
    tts = StubTTS()
    stt = StubSTT()
    orchestrator = PipelineOrchestrator(
        llm=llm,
        script_model="llama3.2:3b",
        scene_model="llama3.2:3b",
        script_prompt_path=str(script_prompt),
        scene_prompt_path=str(scene_prompt),
        tts=tts,
        stt=stt,
        output_dir=str(tmp_path / "artifacts"),
        enable_render=True,
    )
    stub_render = StubRenderStage(tmp_path / "artifacts" / "render" / "p1_draft.mp4")
    orchestrator.render_stage = stub_render  # type: ignore[assignment]

    artifacts = orchestrator.run(project)
    assert artifacts["script"].title == "Stub Script"
    assert artifacts["timeline"].duration_s == 1.0
    assert (tmp_path / "artifacts" / "run_manifest.json").exists()
    assert (tmp_path / "artifacts" / "script.json").exists()
    assert (tmp_path / "artifacts" / "scene_plan.json").exists()
    assert (tmp_path / "artifacts" / "audio_plan.json").exists()
    assert (tmp_path / "artifacts" / "subtitles.json").exists()
    assert (tmp_path / "artifacts" / "timeline.json").exists()
    assert artifacts["rendered_video_path"].endswith("p1_draft.mp4")

    llm_first, tts_first, stt_first, render_first = llm.calls, tts.calls, stt.calls, stub_render.calls
    artifacts_second = orchestrator.run(project)
    assert artifacts_second["script"].title == "Stub Script"
    assert llm.calls == llm_first
    assert tts.calls == tts_first
    assert stt.calls == stt_first
    assert stub_render.calls == render_first

