from src.domain.schemas import (
    AudioPlanV1,
    AudioTrackV1,
    SceneCardV1,
    ScenePlanV1,
    ShotSpecV1,
    UtteranceV1,
)
from src.pipeline.stages.subtitle_stage import SubtitleStage
from src.pipeline.stages.timeline_stage import TimelineStage


def test_subtitle_stage_from_audio_plan() -> None:
    audio_plan = AudioPlanV1(
        audio_plan_version="v1",
        project_id="p1",
        tracks=[
            AudioTrackV1(
                speaker="narrator",
                utterances=[
                    UtteranceV1(
                        utterance_index=0,
                        speaker="narrator",
                        text="hello world",
                        start_time_s=0.0,
                        duration_s=1.2,
                    )
                ],
            )
        ],
    )
    subtitles = SubtitleStage().run(audio_plan)
    assert subtitles.cues[0].text == "hello world"
    assert subtitles.cues[0].end_time_s == 1.2


def test_timeline_stage_builds_from_scene_mapping() -> None:
    scene_plan = ScenePlanV1(
        scene_plan_version="v1",
        project_id="p1",
        scenes=[
            SceneCardV1(
                scene_index=0,
                visual_intent="intro",
                shots=[
                    ShotSpecV1(
                        shot_index=0,
                        shot_type="establishing",
                        duration_estimate_s=2.0,
                        camera_prompt="wide",
                        background_prompt="city",
                    )
                ],
                narration_utterances=[0],
            )
        ],
    )
    audio_plan = AudioPlanV1(
        audio_plan_version="v1",
        project_id="p1",
        tracks=[
            AudioTrackV1(
                speaker="narrator",
                utterances=[
                    UtteranceV1(
                        utterance_index=0,
                        speaker="narrator",
                        text="narration",
                        duration_s=1.5,
                    )
                ],
            )
        ],
    )
    timeline = TimelineStage().run(project_id="p1", scene_plan=scene_plan, audio_plan=audio_plan)
    assert timeline.duration_s == 1.5
    assert timeline.scenes[0].duration_s == 1.5

