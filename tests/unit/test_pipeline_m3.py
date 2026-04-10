from __future__ import annotations

from pathlib import Path

from src.domain.schemas import ProjectSpecV1
from src.pipeline.orchestrator import PipelineOrchestrator
from src.providers.llm.base import LLMJsonClient
from src.providers.stt.base import STTClient
from src.providers.tts.base import TTSClient


class FakeLLM(LLMJsonClient):
    def generate_json(self, *, model: str, system_prompt: str, user_prompt: str) -> dict:
        if "scene planner" in system_prompt.lower():
            return {
                "scene_plan_version": "v1",
                "project_id": "p1",
                "scenes": [
                    {
                        "scene_index": 0,
                        "visual_intent": "clean intro",
                        "shots": [
                            {
                                "shot_index": 0,
                                "shot_type": "establishing",
                                "duration_estimate_s": 2.0,
                                "camera_prompt": "slow push",
                                "background_prompt": "workspace desk",
                            }
                        ],
                        "narration_utterances": [0],
                    }
                ],
            }
        return {
            "script_version": "v1",
            "project_id": "p1",
            "title": "M3 Script",
            "scenes": [
                {
                    "scene_index": 0,
                    "scene_title": "Intro",
                    "visual_description": "Clean desk shot.",
                    "narration": None,
                    "dialogue": [
                        {"utterance_index": 0, "speaker": "narrator", "text": "First line"},
                        {"utterance_index": 1, "speaker": "narrator", "text": "Second line"},
                    ],
                    "duration_estimate_s": 3.0,
                }
            ],
        }


class FakeTTS(TTSClient):
    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        output_wav_path.write_bytes(b"RIFFFAKE")
        # Keep deterministic timing: 0.5s base + 0.1 per word.
        return 0.5 + (0.1 * len(text.split()))


class FakeSTT(STTClient):
    def transcribe_text(self, *, audio_wav_path: Path, language: str) -> str:
        _ = language
        return f"transcribed:{audio_wav_path.stem}"


def test_orchestrator_m3_generates_audio_and_subtitles(tmp_path: Path) -> None:
    script_prompt = tmp_path / "script.md"
    scene_prompt = tmp_path / "scene.md"
    script_prompt.write_text("You are a script writer.", encoding="utf-8")
    scene_prompt.write_text("You are a scene planner.", encoding="utf-8")

    orchestrator = PipelineOrchestrator(
        llm=FakeLLM(),
        script_model="llama3.2:3b",
        scene_model="llama3.2:3b",
        script_prompt_path=str(script_prompt),
        scene_prompt_path=str(scene_prompt),
        tts=FakeTTS(),
        stt=FakeSTT(),
        output_dir=str(tmp_path / "artifacts"),
        default_voice_profile="amy-medium",
    )
    project = ProjectSpecV1.model_validate(
        {
            "spec_version": "v1",
            "project_id": "p1",
            "brief": "Create short ad.",
            "constraints": {"language": "en", "tone": "bold", "style": "minimal"},
            "output": {"resolution": {"width": 1920, "height": 1080}, "fps": 30, "format": "mp4"},
        }
    )

    artifacts = orchestrator.run(project)
    assert "audio_plan" in artifacts
    assert "subtitles" in artifacts

    audio_plan = artifacts["audio_plan"]
    subtitles = artifacts["subtitles"]
    assert audio_plan.tracks[0].utterances[0].start_time_s == 0.0
    assert audio_plan.tracks[0].utterances[1].start_time_s is not None
    assert subtitles.cues[0].text.startswith("transcribed:utt_")
    assert subtitles.cues[0].end_time_s > subtitles.cues[0].start_time_s

