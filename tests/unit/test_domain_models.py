from src.domain.models import ProjectSpec, SceneSpec, ShotSpec, SubtitleCue, Timeline, TimelineScene, VoiceTrack


def test_domain_model_shapes() -> None:
    project = ProjectSpec(project_id="p1", brief="x", language="en", tone="cinematic", style="minimal")
    scene = SceneSpec(scene_index=0, scene_title="Intro", visual_description="Desk shot")
    shot = ShotSpec(
        shot_index=0,
        shot_type="establishing",
        duration_estimate_s=2.0,
        camera_prompt="wide",
        background_prompt="office",
    )
    voice = VoiceTrack(speaker="narrator", voice_profile="default", utterance_indices=[0, 1])
    cue = SubtitleCue(cue_index=0, start_time_s=0.0, end_time_s=1.0, text="hello")
    timeline = Timeline(duration_s=2.0, scenes=[TimelineScene(scene_index=0, start_time_s=0.0, duration_s=2.0)])

    assert project.project_id == "p1"
    assert scene.scene_title == "Intro"
    assert shot.shot_type == "establishing"
    assert voice.utterance_indices == [0, 1]
    assert cue.text == "hello"
    assert timeline.duration_s == 2.0

