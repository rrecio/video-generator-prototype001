from __future__ import annotations

from pathlib import Path

from src.domain.schemas import (
    AudioPlanV1,
    AudioTrackV1,
    ProjectConstraintsV1,
    ProjectOutputV1,
    ProjectResolutionV1,
    ProjectSpecV1,
    SceneCardV1,
    ScenePlanV1,
    ShotSpecV1,
    SubtitleCueV1,
    SubtitlesV1,
    UtteranceV1,
)
from src.pipeline.stages.render_stage import RenderStage
from src.render.timeline_builder import TimelineBuilder


class FakeFFmpegRunner:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def render_color_video(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        output_path: Path = kwargs["output_path"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"FAKE_MP4")

    def apply_subtitle_pngs_to_video(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
        import shutil
        output_path: Path = kwargs["output_path"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kwargs["base_video"], output_path)


def test_timeline_builder_uses_narration_mapping() -> None:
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
                        background_prompt="office",
                    )
                ],
                narration_utterances=[0, 1],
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
                    UtteranceV1(utterance_index=0, speaker="narrator", text="a", duration_s=1.2),
                    UtteranceV1(utterance_index=1, speaker="narrator", text="b", duration_s=0.8),
                ],
            )
        ],
    )

    timeline = TimelineBuilder().build(project_id="p1", scene_plan=scene_plan, audio_plan=audio_plan)
    assert timeline.duration_s == 2.0
    assert timeline.scenes[0].start_time_s == 0.0
    assert timeline.scenes[0].duration_s == 2.0


def test_render_stage_writes_srt_and_returns_output(tmp_path: Path) -> None:
    project = ProjectSpecV1(
        spec_version="v1",
        project_id="p1",
        brief="x",
        constraints=ProjectConstraintsV1(language="en", tone="neutral", style="simple"),
        output=ProjectOutputV1(
            resolution=ProjectResolutionV1(width=1280, height=720),
            fps=30,
            format="mp4",
        ),
    )
    audio_plan = AudioPlanV1(
        audio_plan_version="v1",
        project_id="p1",
        tracks=[AudioTrackV1(speaker="narrator", utterances=[])],
    )
    subtitles = SubtitlesV1(
        subtitles_version="v1",
        project_id="p1",
        language="en",
        cues=[SubtitleCueV1(cue_index=0, start_time_s=0.0, end_time_s=1.0, text="hello")],
    )

    from src.domain.schemas import TimelineV1, TimelineScenePlacementV1

    timeline = TimelineV1(
        timeline_version="v1",
        project_id="p1",
        duration_s=1.0,
        scenes=[TimelineScenePlacementV1(scene_index=0, start_time_s=0.0, duration_s=1.0)],
    )
    fake_ffmpeg = FakeFFmpegRunner()
    stage = RenderStage(output_dir=tmp_path, ffmpeg_runner=fake_ffmpeg)  # type: ignore[arg-type]
    output = stage.run(project_spec=project, audio_plan=audio_plan, subtitles=subtitles, timeline=timeline)
    assert output.exists()
    assert output.name == "p1_draft.mp4"
    assert len(fake_ffmpeg.calls) == 1
    srt_path = tmp_path / "render" / "subtitles.srt"
    assert srt_path.exists()

