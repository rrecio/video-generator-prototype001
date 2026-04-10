import pytest

from src.domain.schemas import (
    AudioPlanV1,
    ProjectConstraintsV1,
    ProjectOutputV1,
    ProjectResolutionV1,
    ProjectSpecV1,
    ScriptSceneV1,
    ScriptV1,
    ShotSpecV1,
    SceneCardV1,
    ScenePlanV1,
    SubtitleCueV1,
    SubtitlesV1,
    TimelineScenePlacementV1,
    TimelineV1,
    UtteranceV1,
)


def test_project_spec_validates() -> None:
    spec = ProjectSpecV1.model_validate(
        {
            "spec_version": "v1",
            "project_id": "p1",
            "brief": "A test brief",
            "constraints": {
                "language": "en",
                "tone": "cinematic",
                "style": "docu",
                "target_duration_s": 60.0,
                "aspect_ratio": "16:9",
                "max_scenes": 3,
                "seed": 1,
            },
            "output": {
                "resolution": {"width": 1920, "height": 1080},
                "fps": 30,
                "format": "mp4",
            },
        }
    )
    assert spec.project_id == "p1"


def test_script_scenes_non_empty() -> None:
    with pytest.raises(ValueError):
        ScriptV1.model_validate(
            {
                "script_version": "v1",
                "project_id": "p1",
                "title": "t",
                "scenes": [],
            }
        )


def test_subtitle_cues_order_validation() -> None:
    with pytest.raises(ValueError):
        SubtitlesV1.model_validate(
            {
                "subtitles_version": "v1",
                "project_id": "p1",
                "language": "en",
                "cues": [
                    {"cue_index": 0, "start_time_s": 2.0, "end_time_s": 3.0, "text": "B"},
                    {"cue_index": 1, "start_time_s": 1.0, "end_time_s": 1.5, "text": "A"},
                ],
            }
        )


def test_audio_plan_validates() -> None:
    audio = AudioPlanV1.model_validate(
        {
            "audio_plan_version": "v1",
            "project_id": "p1",
            "tracks": [
                {
                    "speaker": "narrator",
                    "voice_profile": "amy-medium",
                    "utterances": [
                        {"utterance_index": 0, "speaker": "narrator", "text": "Hello"},
                    ],
                }
            ],
        }
    )
    assert audio.tracks[0].utterances[0].utterance_index == 0


def test_scene_plan_validates() -> None:
    plan = ScenePlanV1.model_validate(
        {
            "scene_plan_version": "v1",
            "project_id": "p1",
            "scenes": [
                {
                    "scene_index": 0,
                    "visual_intent": "wide shot",
                    "shots": [
                        {
                            "shot_index": 0,
                            "shot_type": "establishing",
                            "duration_estimate_s": 2.0,
                            "camera_prompt": "wide camera",
                            "background_prompt": "city street",
                        }
                    ],
                    "narration_utterances": [0],
                }
            ],
        }
    )
    assert plan.scenes[0].shots[0].shot_type == "establishing"


def test_timeline_validates_scene_placements() -> None:
    tl = TimelineV1.model_validate(
        {
            "timeline_version": "v1",
            "project_id": "p1",
            "duration_s": 10.0,
            "scenes": [
                {"scene_index": 0, "start_time_s": 0.0, "duration_s": 4.0},
                {"scene_index": 1, "start_time_s": 4.0, "duration_s": 6.0},
            ],
        }
    )
    assert tl.duration_s == 10.0

