from __future__ import annotations

from pathlib import Path

from src.domain.schemas import ProjectSpecV1
from src.pipeline.orchestrator import PipelineOrchestrator
from src.providers.llm.base import LLMJsonClient


class FakeLLM(LLMJsonClient):
    def generate_json(self, *, model: str, system_prompt: str, user_prompt: str) -> dict:
        if "scene planner" in system_prompt.lower():
            return {
                "scene_plan_version": "v1",
                "project_id": "p1",
                "scenes": [
                    {
                        "scene_index": 0,
                        "visual_intent": "cinematic opening",
                        "shots": [
                            {
                                "shot_index": 0,
                                "shot_type": "establishing",
                                "duration_estimate_s": 2.5,
                                "camera_prompt": "slow dolly in",
                                "background_prompt": "city skyline at dawn",
                            }
                        ],
                        "narration_utterances": [0],
                    }
                ],
            }
        return {
            "script_version": "v1",
            "project_id": "p1",
            "title": "Test Script",
            "scenes": [
                {
                    "scene_index": 0,
                    "scene_title": "Opening",
                    "visual_description": "Aerial city shot.",
                    "narration": "Welcome to the story.",
                    "dialogue": [
                        {
                            "utterance_index": 0,
                            "speaker": "narrator",
                            "text": "Welcome to the story.",
                        }
                    ],
                    "duration_estimate_s": 4.0,
                }
            ],
        }


def test_orchestrator_runs_script_then_scene(tmp_path: Path) -> None:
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
    )
    project = ProjectSpecV1.model_validate(
        {
            "spec_version": "v1",
            "project_id": "p1",
            "brief": "Create a short brand story.",
            "constraints": {"language": "en", "tone": "cinematic", "style": "minimal"},
            "output": {"resolution": {"width": 1920, "height": 1080}, "fps": 30, "format": "mp4"},
        }
    )

    artifacts = orchestrator.run(project)
    assert artifacts["script"].title == "Test Script"
    assert artifacts["scene_plan"].scenes[0].shots[0].shot_type == "establishing"

