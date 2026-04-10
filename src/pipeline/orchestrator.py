from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import time

from src.domain.schemas import AudioPlanV1, AvatarPlanV1, ProjectSpecV1, ScenePlanV1, ScriptV1, SubtitlesV1, TimelineV1
from src.pipeline.prompt_loader import load_prompt
from src.pipeline.stages.audio_stage import AudioStage
from src.pipeline.stages.avatar_stage import AvatarStage
from src.pipeline.stages.image_stage import ImageStage
from src.pipeline.stages.render_stage import RenderStage
from src.pipeline.stages.scene_stage import SceneStage
from src.pipeline.stages.script_stage import ScriptStage
from src.pipeline.stages.subtitle_stage import SubtitleStage
from src.pipeline.stages.timeline_stage import TimelineStage
from src.providers.avatar.base import AvatarClient
from src.providers.llm.base import LLMJsonClient
from src.providers.media.base import MediaAssetClient
from src.providers.stt.base import STTClient
from src.providers.tts.base import TTSClient
from src.storage.artifacts import ArtifactStore
from src.storage.run_manifest import RunManifestStore

@dataclass(frozen=True)
class PipelineStepResult:
    step_name: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]


class PipelineOrchestrator:
    def __init__(
        self,
        *,
        llm: LLMJsonClient,
        script_model: str,
        scene_model: str,
        script_prompt_path: str,
        scene_prompt_path: str,
        tts: TTSClient | None = None,
        stt: STTClient | None = None,
        media: MediaAssetClient | None = None,
        avatar: AvatarClient | None = None,
        avatar_image_path: str | None = None,
        avatar_pip_width: int = 380,
        avatar_pip_height: int = 380,
        avatar_pip_position: str = "bottom-left",
        output_dir: str | None = None,
        default_voice_profile: str = "default",
        enable_render: bool = False,
        styled_subtitles: bool = False,
        retry_attempts: int = 2,
        retry_backoff_s: float = 0.8,
    ):
        self.output_dir = Path(output_dir or "artifacts/latest")
        self.retry_attempts = max(retry_attempts, 1)
        self.retry_backoff_s = max(retry_backoff_s, 0.0)
        script_prompt = load_prompt(Path(script_prompt_path))
        scene_prompt = load_prompt(Path(scene_prompt_path))
        self.script_stage = ScriptStage(llm=llm, model=script_model, system_prompt=script_prompt)
        self.scene_stage = SceneStage(llm=llm, model=scene_model, system_prompt=scene_prompt)
        self.image_stage = ImageStage(media=media) if media is not None else None
        self.audio_stage = (
            AudioStage(
                tts=tts,
                output_dir=self.output_dir,
                default_voice_profile=default_voice_profile,
            )
            if tts is not None
            else None
        )
        self.subtitle_stage = SubtitleStage(stt=stt, styled_subtitles=styled_subtitles) if tts is not None else None
        self.timeline_stage = TimelineStage() if tts is not None else None
        self.render_stage = (
            RenderStage(output_dir=self.output_dir)
            if (tts is not None and enable_render)
            else None
        )
        self.avatar_stage = (
            AvatarStage(avatar=avatar, output_dir=self.output_dir)
            if (avatar is not None and avatar_image_path is not None)
            else None
        )
        self.avatar_image_path = Path(avatar_image_path) if avatar_image_path else None
        self.avatar_pip_width = avatar_pip_width
        self.avatar_pip_height = avatar_pip_height
        self.avatar_pip_position = avatar_pip_position
        self.artifacts = ArtifactStore(self.output_dir)
        self.manifest = RunManifestStore(self.output_dir)

    def run(self, project_spec: ProjectSpecV1 | dict[str, Any]) -> dict[str, Any]:
        spec = project_spec if isinstance(project_spec, ProjectSpecV1) else ProjectSpecV1.model_validate(project_spec)
        run_id = f"run_{int(time.time())}"
        self.manifest.init_manifest(run_id=run_id, project_id=spec.project_id)

        spec_path = self.artifacts.write_model("project_spec", spec)
        self.manifest.append_stage(
            run_id=run_id,
            stage_name="project_spec",
            input_payload={"project_id": spec.project_id},
            output_artifact=str(spec_path),
            cached=False,
        )

        script_input = spec.model_dump(mode="json")
        cached_script_meta = self.manifest.has_stage(stage_name="script", input_payload=script_input)
        if cached_script_meta and self.artifacts.exists("script"):
            script = self.artifacts.read_model("script", ScriptV1)
            script_cached = True
        else:
            script = self._with_retry(lambda: self.script_stage.run(spec))
            self.artifacts.write_model("script", script)
            script_cached = False
        self.manifest.append_stage(
            run_id=run_id,
            stage_name="script",
            input_payload=script_input,
            output_artifact=str(self.artifacts.artifact_path("script")),
            cached=script_cached,
        )

        scene_input = {"project_spec": script_input, "script": script.model_dump(mode="json")}
        cached_scene_meta = self.manifest.has_stage(stage_name="scene_plan", input_payload=scene_input)
        if cached_scene_meta and self.artifacts.exists("scene_plan"):
            scene_plan = self.artifacts.read_model("scene_plan", ScenePlanV1)
            scene_cached = True
        else:
            scene_plan = self._with_retry(lambda: self.scene_stage.run(spec, script))
            self.artifacts.write_model("scene_plan", scene_plan)
            scene_cached = False
        self.manifest.append_stage(
            run_id=run_id,
            stage_name="scene_plan",
            input_payload=scene_input,
            output_artifact=str(self.artifacts.artifact_path("scene_plan")),
            cached=scene_cached,
        )

        artifacts: dict[str, Any] = {
            "project_spec": spec,
            "script": script,
            "scene_plan": scene_plan,
        }
        if self.audio_stage is not None and self.subtitle_stage is not None:
            audio_input = {"script": script.model_dump(mode="json")}
            cached_audio_meta = self.manifest.has_stage(stage_name="audio_plan", input_payload=audio_input)
            if cached_audio_meta and self.artifacts.exists("audio_plan"):
                audio_plan = self.artifacts.read_model("audio_plan", AudioPlanV1)
                audio_cached = True
            else:
                audio_plan = self.audio_stage.run(script)
                self.artifacts.write_model("audio_plan", audio_plan)
                audio_cached = False

            subtitle_input = {"audio_plan": audio_plan.model_dump(mode="json"), "language": spec.constraints.language}
            cached_subtitle_meta = self.manifest.has_stage(stage_name="subtitles", input_payload=subtitle_input)
            if cached_subtitle_meta and self.artifacts.exists("subtitles"):
                subtitles = self.artifacts.read_model("subtitles", SubtitlesV1)
                subtitle_cached = True
            else:
                subtitles = self.subtitle_stage.run(audio_plan, language=spec.constraints.language)
                self.artifacts.write_model("subtitles", subtitles)
                subtitle_cached = False

            artifacts["audio_plan"] = audio_plan
            artifacts["subtitles"] = subtitles
            self.manifest.append_stage(
                run_id=run_id,
                stage_name="audio_plan",
                input_payload=audio_input,
                output_artifact=str(self.artifacts.artifact_path("audio_plan")),
                cached=audio_cached,
            )
            self.manifest.append_stage(
                run_id=run_id,
                stage_name="subtitles",
                input_payload=subtitle_input,
                output_artifact=str(self.artifacts.artifact_path("subtitles")),
                cached=subtitle_cached,
            )
            if self.timeline_stage is not None:
                timeline_input = {
                    "scene_plan": scene_plan.model_dump(mode="json"),
                    "audio_plan": audio_plan.model_dump(mode="json"),
                }
                cached_timeline_meta = self.manifest.has_stage(stage_name="timeline", input_payload=timeline_input)
                if cached_timeline_meta and self.artifacts.exists("timeline"):
                    timeline = self.artifacts.read_model("timeline", TimelineV1)
                    timeline_cached = True
                else:
                    scene_titles = {s.scene_index: s.scene_title for s in script.scenes}
                    timeline = self.timeline_stage.run(
                        project_id=spec.project_id,
                        scene_plan=scene_plan,
                        audio_plan=audio_plan,
                        scene_titles=scene_titles,
                    )
                    self.artifacts.write_model("timeline", timeline)
                    timeline_cached = False
                artifacts["timeline"] = timeline
                self.manifest.append_stage(
                    run_id=run_id,
                    stage_name="timeline",
                    input_payload=timeline_input,
                    output_artifact=str(self.artifacts.artifact_path("timeline")),
                    cached=timeline_cached,
                )
                if self.render_stage is not None:
                    scene_images = None
                    if self.image_stage is not None:
                        scene_images = self.image_stage.run(scene_plan, self.output_dir, script=script)

                    avatar_plan: AvatarPlanV1 | None = None
                    if self.avatar_stage is not None and self.avatar_image_path is not None:
                        avatar_input = {"audio_plan": audio_plan.model_dump(mode="json")}
                        cached_avatar_meta = self.manifest.has_stage(stage_name="avatar_plan", input_payload=avatar_input)
                        if cached_avatar_meta and self.artifacts.exists("avatar_plan"):
                            avatar_plan = self.artifacts.read_model("avatar_plan", AvatarPlanV1)
                            avatar_cached = True
                        else:
                            avatar_plan = self.avatar_stage.run(
                                audio_plan=audio_plan,
                                avatar_image_path=self.avatar_image_path,
                            )
                            self.artifacts.write_model("avatar_plan", avatar_plan)
                            avatar_cached = False
                        artifacts["avatar_plan"] = avatar_plan
                        self.manifest.append_stage(
                            run_id=run_id,
                            stage_name="avatar_plan",
                            input_payload=avatar_input,
                            output_artifact=str(self.artifacts.artifact_path("avatar_plan")),
                            cached=avatar_cached,
                        )

                    render_input = {
                        "timeline": timeline.model_dump(mode="json"),
                        "format": spec.output.format,
                    }
                    cached_render_meta = self.manifest.has_stage(stage_name="render", input_payload=render_input)
                    if cached_render_meta and Path(cached_render_meta["output_artifact"]).exists():
                        rendered_path = Path(cached_render_meta["output_artifact"])
                        render_cached = True
                    else:
                        rendered_path = self.render_stage.run(
                            project_spec=spec,
                            audio_plan=audio_plan,
                            subtitles=subtitles,
                            timeline=timeline,
                            scene_images=scene_images,
                            avatar_plan=avatar_plan,
                            avatar_pip_width=self.avatar_pip_width,
                            avatar_pip_height=self.avatar_pip_height,
                            avatar_pip_position=self.avatar_pip_position,
                        )
                        render_cached = False
                    artifacts["rendered_video_path"] = str(rendered_path)
                    self.manifest.append_stage(
                        run_id=run_id,
                        stage_name="render",
                        input_payload=render_input,
                        output_artifact=str(rendered_path),
                        cached=render_cached,
                    )
        return artifacts

    def _with_retry(self, fn):  # type: ignore[no-untyped-def]
        last_exc: Exception | None = None
        for attempt in range(1, self.retry_attempts + 1):
            try:
                return fn()
            except Exception as exc:  # pragma: no cover
                last_exc = exc
                if attempt >= self.retry_attempts:
                    break
                time.sleep(self.retry_backoff_s * attempt)
        if last_exc is None:
            raise RuntimeError("retry wrapper failed without exception")
        raise last_exc

